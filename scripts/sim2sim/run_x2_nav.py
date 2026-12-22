"""500 Hz X2 closed-loop evaluation on single obstacles and continuous corridors."""
import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for pkg in ("che_lab", "beyondAMP", "rsl_rl_amp"):
    sys.path.insert(0, str(ROOT / "source" / pkg))

from che_lab.core.embodiment import get_embodiment_spec
from che_lab.core.mjcf_builder import (
    NavigationScenario, ObstacleBox, build_arena_mjcf, get_mujoco_joint_bindings, reset_robot_in_mujoco,
)
from che_lab.core.nav_teacher import load_teacher
from che_lab.core.x2_corridor import (CORRIDOR_SECONDS, MIXED_SECONDS, MIXED_WIDTH, CorridorMeter,
                                      MixedMeter, milestones, route_name)
from che_lab.core.x2_transfer import (
    DYNAMICS, IMPACT_PROFILES, PROFILES, ImpactSchedule, PushRecovery, PushSchedule, TransferNoise,
    balanced, sample_dynamics,
)
from che_lab.core.x2_table import LEG, TABLE_SECONDS, TOP, TOP_WIDTH, TableMeter, check_table
from che_lab.core.x2_door import (DOOR_WIDTH, DOOR_THICKNESS, DOOR_SECONDS, WALL_HEIGHT,
                                 WALL_SPAN, door_progress)
from che_lab.core.x2_beam import (
    BEAM_SECONDS, BEAM_SIZE, HEAD_RADIUS, LOOK_UP, beam_commands, beam_progress,
)
from che_lab.core.x2_estimator import SensorState
from che_lab.core.x2_nav import local_xy
from che_lab.core.obs_builder import build_obs_posture_5d_np, projected_gravity_from_quat_np
from che_lab.core.perception import quat_wxyz_to_yaw_np
from che_lab.core.x2_nav import (
    CAMERA, DT, POST_SIZE, VISION_PERIOD, Approach, DepthStream, StopMeter, applied_action,
    course_layout, student_state, with_course_heading,
)
from rsl_rl_amp.modules.nav_gtrxl import EndToEndStudent, ReferenceMemory, VisualMemory, navigation_model


class OnnxStudent:
    """Single-stream inference with explicit state. Never load the training model."""

    def __init__(self, path, spec):
        import onnxruntime as ort
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.pitch = meta.get("head_pitch", 0.)
        self.estimated_state = meta.get("estimated_state", False)
        if meta["onnx_sha256"] != sha256(path.read_bytes()).hexdigest():
            raise ValueError("ONNX and metadata mismatch")
        if list(spec.active_joint_names) != meta["joints"]:
            raise ValueError("X2 joint order mismatch")
        np.testing.assert_allclose(meta["action_scale"], spec.active_action_scale)
        np.testing.assert_allclose(meta["default_position"], spec.default_active_pos)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.names = [x.name for x in self.session.get_inputs()]
        memory = {"EndToEndStudent": VisualMemory, "GoalVisualStudent": ReferenceMemory}.get(meta.get("model_type"))
        self.end_to_end = (memory is not None and
                           self.names == ["state", "image", "capture_tick", "reset", *memory._fields])
        if not self.end_to_end and "landmark" not in self.names:
            raise ValueError("Unrecognized navigation policy state")
        self.cache = [np.zeros(v.shape, dtype=np.int64 if v.type == "tensor(int64)" else np.float32)
                      for v in self.session.get_inputs()[4:]]
        self.cache[self.names[4:].index("stamp")].fill(-1)
        self.first = True

    def __call__(self, obs, stream):
        values = [obs.numpy(), stream.image.numpy(), stream.stamp.numpy(), np.array([self.first])]
        action, *self.cache = self.session.run(None, dict(zip(self.names, values + self.cache)))
        self.first = False
        return torch.from_numpy(action), None if self.end_to_end else int(self.cache[self.names[4:].index("landmark")][0, 0])


def head_depth(model, data):
    cam = CAMERA
    head = data.body("head_pitch_link")
    rotation = head.xmat.reshape(3, 3)
    origin = head.xpos + rotation @ cam.position
    v, u = np.indices((cam.height, cam.width))
    c, s = np.cos(cam.pitch), np.sin(cam.pitch)
    up = (cam.cy - v) / cam.fy
    rays = np.stack((c + s * up, (cam.cx - u) / cam.fx, -s + c * up), -1).reshape(-1, 3)
    lengths = np.linalg.norm(rays, axis=1)
    directions = (rays / lengths[:, None]) @ rotation.T
    ids = np.empty(len(lengths), dtype=np.int32)
    dist = np.empty(len(lengths))
    # Exclude the visual goal marker and head housing, retain arms and torso.
    groups = np.array([1, 1, 1, 1, 0, 0], dtype=np.uint8)
    mujoco.mj_multiRay(model, data, origin, directions.ravel(), groups, True, head.id,
                       ids, dist, None, len(dist), cam.far * lengths.max())
    return torch.tensor((dist / lengths).reshape(1, cam.height, cam.width), dtype=torch.float32)


def batch(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32).unsqueeze(0)


def table_boxes(front, bottom, length, width):
    top = ObstacleBox("top", (front + length/2, 0., bottom + TOP/2), (length/2, TOP_WIDTH/2, TOP/2))
    legs = tuple(ObstacleBox(f"leg_{i}_{side}", (x, sign*(width+LEG)/2, bottom/2),
                             (LEG/2, LEG/2, bottom/2))
                 for i, x in enumerate((front + LEG/2, front + length - LEG/2))
                 for side, sign in (("left", 1), ("right", -1)))
    return (top, *legs)


@torch.no_grad()
def run(output, student=None, brake_at=.62, contact_time=None, *, layout=(3., 0., 0., 0., 0.),
        noise=False, seed=0, blind=False, course="straight", door_thickness=DOOR_THICKNESS,
        sim2real="off", blackout=None, dynamics="off", friction_scale=None, push_velocity=None,
        end_to_end=False, mask_depth=False, save_trace=False, open_lane=False, sensors_only=False,
        push_profile="default", estimated_state=False):
    if estimated_state and not end_to_end:
        raise ValueError("Estimated observations require the end-to-end student")
    if push_profile != "default" and (course != "beam" or not end_to_end or push_velocity is not None):
        raise ValueError("Impact profiles require an end-to-end beam run without --push_velocity")
    if sensors_only and sim2real == "off":
        raise ValueError("Select a sim2real sensor profile")
    if open_lane and (course != "beam" or not student):
        raise ValueError("Open-lane comparison requires a beam course and navigation student")
    if save_trace and not student:
        raise ValueError("A navigation policy is required for a parity trace")
    if end_to_end and not student:
        raise ValueError("End-to-end evaluation requires a student")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    spec = get_embodiment_spec("x2", 29)
    gx, gy, start_yaw, px, py = map(float, layout[:5])
    boxes = ()
    beam = course == "beam"
    table = course == "table"
    if table:
        length, width = map(float, layout[5:7])
        # Layouts travel as float32, including exact envelope endpoints.
        check_table(*(round(x, 6) for x in (py, length, width)))
        boxes = table_boxes(px, py, length, width)
        transit = TableMeter(batch(layout))
    door = course == "door"
    mixed = course == "mixed"
    corridor = course in ("corridor", "mixed")
    if not table:
        width = MIXED_WIDTH if mixed else DOOR_WIDTH
    cy = float(layout[8]) if mixed else 0.
    if corridor:
        bx, bottom, door_x = map(float, layout[5:8])
        transit = (MixedMeter if mixed else CorridorMeter)(batch(layout), door_thickness)
    if door or corridor:
        center = door_x if corridor else px
        boxes = tuple(ObstacleBox(name, (center, cy + sign * (WALL_SPAN + width) / 2, WALL_HEIGHT / 2),
                                  (door_thickness / 2, WALL_SPAN / 2, WALL_HEIGHT / 2))
                      for name, sign in (("left", 1), ("right", -1)))
    if (beam and not open_lane) or corridor:
        if beam:
            bx, bottom = px, py
        boxes += (ObstacleBox("beam", (bx, 0., bottom + BEAM_SIZE[2] / 2.), tuple(s / 2 for s in BEAM_SIZE)),)
    if course == "pillar" or corridor:
        boxes += (ObstacleBox("post", (px, py, .81), tuple(s / 2 for s in POST_SIZE)),)
    if mixed and layout[9]:
        boxes += (ObstacleBox("repeat", (layout[9], layout[10], .81), tuple(s / 2 for s in POST_SIZE)),)
    scenario = NavigationScenario(course, (0., 0.), (gx, gy), boxes)
    model, data, scenario = build_arena_mjcf("x2", scenario, sim_dt=.002,
                                             head_guard_radius=HEAD_RADIUS if beam or door or corridor or table else None)
    dyn = sample_dynamics(dynamics, seed) if dynamics != "off" else None
    if dyn:
        robot = model.body_rootid == model.body("pelvis").id
        model.body_mass[robot] *= dyn.mass
        model.body_inertia[robot] *= dyn.mass
        mujoco.mj_setConst(model, data)
    reset_robot_in_mujoco(model, data, spec, yaw=start_yaw)
    obstacles = [model.geom("obs_" + box.name).id for box in boxes]
    if boxes:
        # Use the same rounded coordinates as the compiled collision and ray geometry.
        post_xy = model.geom_pos[obstacles[0], :2]
        body_ids = np.where(model.body_rootid == model.body("pelvis").id)[0]
        colliders = np.where(np.isin(model.geom_bodyid, body_ids)
                             & ((model.geom_contype != 0) | (model.geom_conaffinity != 0)))[0].tolist()
        if not colliders:
            raise ValueError("No robot collision geometries")
    if contact_time is not None:
        if not np.isfinite(contact_time) or contact_time < 2 * model.opt.timestep:
            raise ValueError("Contact time must span at least two simulation steps")
        model.geom_solref[:, 0] = contact_time
        mujoco.mj_forward(model, data)
    q, v, motors = get_mujoco_joint_bindings(model, spec.active_joint_names)
    hq, hv, hm = get_mujoco_joint_bindings(model, spec.extra_locked_joints)
    onnx = None
    learned = False
    pitch = LOOK_UP if beam else 0.
    if student and Path(student).suffix == ".onnx":
        onnx = OnnxStudent(Path(student), spec)
        pitch = onnx.pitch
        learned = onnx.end_to_end
        estimated_state = estimated_state or onnx.estimated_state
    elif student:
        saved = torch.load(student, map_location="cpu", weights_only=True)
        estimated_state = estimated_state or saved["meta"].get("estimated_state", False)
        pitch = saved["meta"].get("head_pitch", 0.)
        net = navigation_model(saved).eval()
        learned = isinstance(net, EndToEndStudent)
        net.load_state_dict(saved["model"])
        memory = net.initial(1)
    else:
        teacher, _ = load_teacher()
    if end_to_end and not learned:
        raise ValueError("Expected EndToEndStudent, refusing legacy controller")
    head_target = np.array([pitch if name == "head_pitch_joint" else 0. for name in spec.extra_locked_joints])
    data.qpos[hq] = head_target
    mujoco.mj_forward(model, data)
    previous = batch([0., 0., start_yaw])
    last = torch.zeros(1, 29)
    plan = None if student else Approach(1, "cpu", brake_at)
    stream = DepthStream(1, "cpu") if noise else DepthStream(1, "cpu", dropout=0., holes=0.)
    perturb = TransferNoise(sim2real, 1, "cpu", seed) if sim2real != "off" else None
    origin = torch.zeros(1, 2)
    friction = strength = 1.
    if perturb:
        stream = DepthStream(1, "cpu", perturb.delay, perturb.dropout, perturb.holes)
    if perturb and not sensors_only:
        u, v_motor = np.random.default_rng(seed+1103).uniform(-1.,1.,2)
        friction = 1. + .12 * perturb.scale * u
        strength = 1. + .025 * perturb.scale * v_motor
    if dyn:
        friction = dyn.friction
        if push_velocity is None and push_profile == "default":
            push_velocity = (dyn.push_x, dyn.push_y)
    if friction_scale is not None:
        if not np.isfinite(friction_scale) or friction_scale <= 0.:
            raise ValueError("Expected a positive friction multiplier")
        friction = friction_scale
    model.geom_friction[:, 0] *= friction
    kp = spec.stiffness_29 * (dyn.stiffness if dyn else 1.)
    kd = spec.damping_29 * (dyn.damping if dyn else 1.)
    push_tick = None
    push = impact = None
    if push_profile != "default":
        push = ImpactSchedule(push_profile, 1, "cpu", seed)
        push.reset(torch.tensor([0]))
        impact = push.plans[0]
        push_velocity = impact.first
    elif push_velocity is not None and any(push_velocity):
        if not np.isfinite(push_velocity).all():
            raise ValueError("Expected a finite planar push")
        push = PushSchedule(course, torch.tensor([dyn.delay_ticks if dyn else 25]))
    recovery = PushRecovery(expected=impact.count if impact else int(push is not None))
    meter = StopMeter(1, "cpu")
    goal = batch(scenario.goal_xy)
    estimator = SensorState(1, "cpu") if estimated_state else None
    goal_start = local_xy(goal, batch(start_yaw))
    errors = []
    output.mkdir(parents=True, exist_ok=True)
    rows, images, poses = [], [], []
    status = "timeout"
    collision = False
    inference_ms = []
    gap = float("inf")
    surface_gap = float("inf")
    bypass = 0
    entered = torch.zeros(1, dtype=torch.bool)
    cleared = not (beam or door)
    early = False
    entry_tick = exit_tick = None
    head_gap = float("inf")
    contact_link = ""
    contact_object = ""
    steps = round((CORRIDOR_SECONDS if corridor else DOOR_SECONDS if door else BEAM_SECONDS if beam else 16.) / DT)
    if mixed:
        steps = round(MIXED_SECONDS / DT)
    if table:
        steps = round(TABLE_SECONDS / DT)
    delivered = []
    states, stamps, actions, frames = [], [], [], {}
    for t in range(steps):
        xy = data.qpos[:2]
        yaw = quat_wxyz_to_yaw_np(data.qpos[3:7])
        gravity = projected_gravity_from_quat_np(data.qpos[3:7])
        pose = batch([*xy, yaw])
        capture = head_depth(model, data) if t % VISION_PERIOD == 0 else None
        if capture is not None:
            images.append(capture.numpy()[0])
            poses.append(data.qpos.copy())
        stamp = stream.stamp.clone()
        if perturb:
            pose = perturb.pose(pose, origin)
            if capture is not None:
                capture = perturb.depth(capture)
        if capture is not None and (blind or (blackout is not None and t*DT >= blackout)):
            capture = torch.zeros_like(capture)
        age = stream.update(t, capture)
        if mask_depth:
            # Remove visual information but keep delivery times and odometry updates.
            stream.image.zero_()
        if t % VISION_PERIOD == stream.delay:
            delivered.append(stream.image[0,0,4:44].numpy()*CAMERA.far)
        start = perf_counter()
        if estimator:
            state = estimator.observe(batch(data.qvel[3:6]), batch(gravity), batch(data.qpos[q]),
                                      batch(data.qvel[v]), last, goal_start, age, stream.stamp > stamp, perturb)
            # Ground truth is used only for scoring, after the observation is complete.
            xy_error = (estimator.pose[:, :2] - local_xy(batch(xy), batch(start_yaw))).norm().item()
            errors.append((abs(state[0, 6].item() - data.qpos[2]), xy_error))
            audit = dict(estimated_x=float(estimator.pose[0, 0]), estimated_y=float(estimator.pose[0, 1]),
                         estimated_yaw=float(estimator.pose[0, 2]), estimated_height=float(state[0, 6]),
                         measured_yaw_error=float(estimator.pose[0, 2]) - (yaw - start_yaw),
                         odometry_error=xy_error)
        else:
            obs = student_state(batch(data.qvel[3:6]), batch(gravity), batch(data.qpos[2]),
                                batch(data.qpos[q] - spec.default_active_pos), batch(data.qvel[v]),
                                last, goal, pose, previous, age)
            if perturb:
                perturb.state(obs)
            if stream.stamp.item() > stamp.item():
                previous = pose
            state = with_course_heading(obs, pose[:, 2] - start_yaw)
        if onnx:
            raw, bypass = onnx(state, stream)
        elif student:
            image = stream.image if stream.stamp.item() > stamp.item() else None
            raw, _, memory = net(state, image, stream.stamp, memory)
            bypass = None if learned else int(memory.landmark[0, 0])
        else:
            cmd = plan.commands()
            if beam:
                cmd = beam_commands(cmd, batch(px - xy[0]), batch(xy[1]))
            x = build_obs_posture_5d_np(spec, data.qvel[3:6], gravity, data.qpos[2],
                                        cmd[0].numpy(), data.qpos[q], data.qvel[v],
                                        last[0].numpy(), height_error=True, heading_error=yaw)
            raw = teacher(batch(x).clamp(-500, 500))
        inference_ms.append((perf_counter() - start) * 1000)
        last = raw if onnx else applied_action(raw, batch(spec.active_action_scale))
        if save_trace:
            states.append(state[0].clone())
            stamps.append(stream.stamp[0].clone())
            actions.append(last[0].clone())
            if stream.stamp.item() > stamp.item():
                frames[t] = stream.image[0].clone()
        command = perturb.actuate(last) if perturb and not sensors_only else last
        if not estimator:
            last = command
        target = spec.default_active_pos + spec.active_action_scale * command[0].numpy()
        if push and push.step(batch(data.qpos[2])).item():
            recovery.start(np.linalg.norm(data.qpos[:2] - scenario.goal_xy), tick=t)
            data.qvel[:2] += push.velocity[0].numpy() if impact else push_velocity
            if push_tick is None:
                push_tick = t
        for _ in range(10):
            torque = kp * (target - data.qpos[q]) - kd * data.qvel[v]
            data.ctrl[motors] = np.clip(strength * torque, -spec.effort_limit_29, spec.effort_limit_29)
            data.ctrl[hm] = np.clip(25 * (head_target - data.qpos[hq]) - 2 * data.qvel[hv], -2.6, 2.6)
            mujoco.mj_step(model, data)
            for ob in obstacles:
                hit = np.any(data.contact.geom == ob, axis=1)
                if hit.any():
                    pair = data.contact.geom[hit][0]
                    other = pair[pair != ob][0]
                    contact_link = model.body(model.geom_bodyid[other]).name
                    contact_object = model.geom(ob).name
                    collision = True
                    break
            if collision:
                break
        mujoco.mj_forward(model, data)
        for post_id in obstacles:
            delta = np.abs(data.xpos[body_ids, :2] - model.geom_pos[post_id, :2]) - model.geom_size[post_id, :2]
            gap = min(gap, float(np.linalg.norm(delta.clip(min=0), axis=1).min()))
            # At 50 Hz, prune using enclosing spheres. Contacts are still tested at 500 Hz.
            lower = (np.linalg.norm(data.geom_xpos[colliders] - data.geom_xpos[post_id], axis=1)
                     - model.geom_rbound[colliders] - model.geom_rbound[post_id])
            for j in np.flatnonzero(lower < surface_gap):
                dist = mujoco.mj_geomDistance(model, data, post_id, colliders[j], 6., None)
                surface_gap = min(surface_gap, dist)
        distance = (goal - batch(data.qpos[:2])).norm(dim=1)
        if plan is not None:
            plan.advance(distance)
        actual_yaw = quat_wxyz_to_yaw_np(data.qpos[3:7])
        dyaw = actual_yaw - yaw
        rate = np.arctan2(np.sin(dyaw), np.cos(dyaw)) / DT
        gx_body, gy_body, gz = projected_gravity_from_quat_np(data.qpos[3:7])
        fallen = (gz > -.35 or data.qpos[2] < .28)
        upright = gz < -.95 and data.qpos[2] >= .58
        if push_tick is not None:
            stable = balanced(gx_body, gy_body, np.linalg.norm(data.qvel[3:5]))
            recovery.step(stable and not (fallen or collision), distance.item())
        if table:
            ready = transit.step(batch(data.qpos[:3]), batch(data.body("head_pitch_link").xpos),
                                 batch(data.xpos[body_ids, 0].min()))
            early = bool(transit.early[0])
            upright = upright and bool(ready[0])
            head_gap = min(head_gap, transit.gap.item())
        if corridor:
            ready = transit.step(batch(data.qpos[:3]), batch(data.body("head_pitch_link").xpos),
                                 batch(data.xpos[body_ids, 0].min()), batch(actual_yaw))
            early = bool(transit.early[0])
            upright = upright and bool(ready[0])
            head_gap = min(head_gap, transit.gap.item())
        if door:
            dx = data.qpos[0] - post_xy[0]
            rear = data.xpos[body_ids, 0].min() - post_xy[0]
            entered, passed, ready = door_progress(
                entered, batch(dx), batch(data.qpos[1]), batch(rear), batch(actual_yaw), door_thickness)
            cleared = bool(passed[0])
            if entered[0] and entry_tick is None:
                entry_tick = t
            if cleared and exit_tick is None:
                exit_tick = t
            early = bool(entered[0]) and not cleared and abs(np.sin(actual_yaw)) <= .94
            upright = upright and bool(ready[0])
        if beam and not open_lane:
            entered, passed, head_margin = beam_progress(
                entered, batch(data.body("head_pitch_link").xpos), batch(post_xy[0]),
                batch(model.geom_pos[post_id, 2] - model.geom_size[post_id, 2]),
                batch(data.xpos[body_ids, 0].min()), batch(data.qpos[2]))
            cleared = bool(passed[0])
            head_gap = min(head_gap, head_margin.item())
            upright = upright and cleared
        _, success = meter.update(distance, batch(data.qvel[:2]), batch(rate), torch.tensor([bool(upright)]),
                                  torch.tensor([bool(fallen) or collision or t == steps - 1]))
        rows.append(dict(tick=t, depth_tick=int(stream.stamp), valid=float(stream.image[:, 1].mean()),
                         x=data.qpos[0], y=data.qpos[1], height=data.qpos[2], distance=float(distance),
                         speed=np.linalg.norm(data.qvel[:2]), yaw_rate=rate, held=int(meter.held),
                         bypass=bypass, collision=collision,
                         tilt_x=gravity[0], tilt_y=gravity[1], pitch_rate=data.qvel[4], push=t in recovery.push_ticks,
                         ankle_pitch_l=target[4], ankle_pitch_r=target[10]))
        if estimator:
            rows[-1].update(audit)
        if table:
            head = data.body("head_pitch_link").xpos
            rows[-1].update(head_x=head[0], head_top=head[2] + HEAD_RADIUS, stage=int(transit.stage[0]),
                            contact_link=contact_link, contact_object=contact_object)
        if beam:
            head = data.body("head_pitch_link").xpos
            rows[-1].update(head_x=head[0], head_top=head[2] + HEAD_RADIUS, entered=int(entered[0]),
                            cleared=cleared, contact_link=contact_link)
        if door:
            rows[-1].update(yaw=actual_yaw, rear_margin=rear - door_thickness/2.,
                            entered=int(entered[0]), cleared=cleared, contact_link=contact_link)
        if corridor:
            rows[-1].update(stage=int(transit.stage[0]), yaw=actual_yaw, contact_link=contact_link,
                            contact_object=contact_object)
        if collision or fallen or early or success.item():
            status = ("collision" if collision else "fall" if fallen else
                      "left_passage" if early and table else "early_turn" if early else "success")
            break
    if save_trace:
        torch.save(dict(states=torch.stack(states), stamps=torch.stack(stamps), actions=torch.stack(actions),
                        images=frames), output / "student_trace.pt")
    with (output / "episode.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(output / "depth.npz", depth_m=np.stack(images), qpos=np.stack(poses),
                        period=VISION_PERIOD, delivered_m=np.stack(delivered) if delivered else [])
    summary = dict(status=status, controller=str(student or "Posture-v2/2500"), brake_at=brake_at,
                   goal_x=gx, goal_y=gy, start_yaw=start_yaw, post_x=px, post_y=py,
                   seed=seed, noise=noise, blind=blind, bypass=rows[-1]["bypass"],
                   min_link_origin_gap_m=gap if boxes else None, min_surface_gap_50hz_m=surface_gap if boxes else None,
                   inference_p95_ms=float(np.percentile(inference_ms, 95)),
                   contact_time_override=contact_time, simulation_dt=model.opt.timestep,
                   duration_s=round(data.time, 5), min_error_m=min(r["distance"] for r in rows),
                   final_error_m=rows[-1]["distance"], held_s=rows[-1]["held"] * DT)
    if estimator:
        summary.update(estimated_state=True, height_mae_m=float(np.mean(errors, axis=0)[0]),
                       odom_final_m=errors[-1][1], odom_max_m=float(np.max(errors, axis=0)[1]))
    if perturb:
        summary.update(sim2real=sim2real, sensors_only=sensors_only,
                       delay_s=stream.delay*DT, dropout=stream.dropout, holes=stream.holes,
                       calibration=perturb.params[0].tolist(), blackout_s=blackout)
    summary.update(end_to_end=learned, mask_depth=mask_depth, dynamics=dynamics,
                   friction_scale=friction, motor_strength=strength,
                   mass_scale=dyn.mass if dyn else 1., stiffness_scale=dyn.stiffness if dyn else 1.,
                   damping_scale=dyn.damping if dyn else 1., push_velocity=push_velocity, push_tick=push_tick,
                   **recovery.report(status == "success"),
                   peak_forward_tilt=max(float(r["tilt_x"]) for r in rows))
    if impact:
        summary.update(push_profile=push_profile, push_kind=impact.kind, delay_ticks=impact.delay,
                       second_push_velocity=impact.second if impact.interval else None,
                       interval_ticks=impact.interval)
    if table:
        summary.update(table_front=summary.pop("post_x"), table_bottom=summary.pop("post_y"),
                       table_length=length, table_width=width, stage=int(transit.stage[0]),
                       contact_object=contact_object, contact_link=contact_link,
                       min_head_gap_m=head_gap if np.isfinite(head_gap) else None)
        summary.pop("min_link_origin_gap_m")
    if beam:
        summary.update(beam_x=summary.pop("post_x"), beam_bottom=summary.pop("post_y"),
                       landmark=summary.pop("bypass"), pitch=pitch, contact_link=contact_link,
                       under_beam=bool(entered[0]), cleared=cleared,
                       min_pelvis_m=min(r["height"] for r in rows), final_pelvis_m=rows[-1]["height"],
                       min_head_gap_m=head_gap if np.isfinite(head_gap) else None)
        summary.pop("min_link_origin_gap_m")
        summary["open_lane"] = open_lane
        if open_lane:
            summary.update(beam_x=None, beam_bottom=None)
    if door:
        summary.update(door_x=summary.pop("post_x"), width=DOOR_WIDTH, thickness=door_thickness,
                       landmark=summary.pop("bypass"), contact_link=contact_link,
                       entered=bool(entered[0]), cleared=cleared, entry_tick=entry_tick, exit_tick=exit_tick,
                       final_yaw_rad=float(actual_yaw))
        summary.pop("post_y")
    if corridor:
        summary.pop("min_link_origin_gap_m")  # horizontal distance is zero under an overhead beam
        summary.update(beam_x=bx, beam_bottom=bottom, door_x=door_x, width=width, thickness=door_thickness,
                       stage=rows[-1]["stage"], contact_object=contact_object, contact_link=contact_link,
                       min_head_gap_m=head_gap if np.isfinite(head_gap) else None,
                       **({} if mixed else milestones([r["stage"] for r in rows],
                                                      None if learned else [r["bypass"] for r in rows])))
        if mixed:
            summary.update(route=route_name(layout), door_y=cy, repeat_x=float(layout[9]), repeat_y=float(layout[10]))
    if learned:
        for key in ("landmark", "bypass", "brake_at"):
            summary.pop(key, None)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary, flush=True)
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--end_to_end", action="store_true", help="Require the rule-free joint policy")
    parser.add_argument("--estimated_state", action="store_true", help="Use only joint, IMU and depth measurements plus initial goal")
    parser.add_argument("--mask_depth", action="store_true", help="Zero visual channels but preserve frame timing")
    parser.add_argument("--open_lane", action="store_true", help="Beam control: remove only the beam, keep goal and guard")
    parser.add_argument("--offset_beam", action="store_true", help="Vary goal direction, distance and initial heading on the beam course")
    parser.add_argument("--save_trace", action="store_true", help="Record policy inputs and outputs for ONNX parity")
    parser.add_argument("--student", type=Path, help="Nav student .pt or .onnx, otherwise run the pinned teacher")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--course", choices=("straight", "turn", "pillar", "beam", "door", "corridor", "mixed", "table"), default="straight")
    parser.add_argument("--table_bottom", type=float, help="Underside clearance (m)")
    parser.add_argument("--table_length", type=float, help="Distance under the tabletop (m)")
    parser.add_argument("--table_width", type=float, help="Clear gap between left and right legs (m)")
    parser.add_argument("--dynamics", choices=("off", *DYNAMICS), default="off")
    parser.add_argument("--friction_scale", type=float, help="Override sliding friction multiplier")
    parser.add_argument("--push_velocity", nargs=2, type=float, help="World x/y delta-v in m/s, 0 0 disables")
    parser.add_argument("--push_profile", choices=("default", *IMPACT_PROFILES), default="default")
    parser.add_argument("--sim2real", choices=("off", *PROFILES), default="off")
    parser.add_argument("--sensors_only", action="store_true",
                        help="Skip the sim2real friction, actuator lag and strength changes")
    parser.add_argument("--require_push", action="store_true",
                        help="Require actual impulse, stable progress and route completion in every trial")
    parser.add_argument("--blackout", type=float, help="Disable depth after this many seconds")
    parser.add_argument("--door_thickness", type=float, default=DOOR_THICKNESS)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", action="store_true", help="Same depth holes and dropout as training")
    parser.add_argument("--blind", action="store_true", help="Control group with no usable depth")
    parser.add_argument("--brake_at", type=float, default=.62)
    parser.add_argument("--contact_time", type=float, help="Override positive MuJoCo solref time constant (s)")
    args = parser.parse_args()
    if args.sensors_only and args.sim2real == "off":
        parser.error("--sensors_only requires --sim2real field or stress")
    if args.push_profile != "default" and (args.push_velocity is not None or args.course != "beam"
                                           or not args.end_to_end):
        parser.error("Use --push_profile with --course beam --end_to_end and no explicit --push_velocity")
    if args.require_push and args.push_profile == "default" and not (any(args.push_velocity) if args.push_velocity is not None
                                  else args.dynamics != "off"):
        parser.error("--require_push requires dynamics or a nonzero --push_velocity")
    if args.trials < 1 or args.seed < 0:
        parser.error("Use at least one trial and a nonnegative seed")
    if not args.student and args.course not in ("straight", "beam"):
        parser.error("The frozen teacher supports straight and beam")
    dims = (args.table_bottom, args.table_length, args.table_width)
    if any(x is not None for x in dims) and args.course != "table":
        parser.error("Table dimensions require --course table")
    try:
        check_table(*dims)
    except ValueError as exc:
        parser.error(str(exc))
    results = []
    for i, layout in enumerate(course_layout(args.course, args.trials, args.seed, offset_beam=args.offset_beam)):
        for j, value in enumerate(dims, start=4):
            if value is not None:
                layout[j] = value
        folder = args.output if args.trials == 1 else args.output / f"trial_{i:03d}"
        run(folder, args.student, args.brake_at, args.contact_time, layout=layout,
            noise=args.noise, blind=args.blind, seed=args.seed + i, course=args.course,
            door_thickness=args.door_thickness, sim2real=args.sim2real, blackout=args.blackout,
            dynamics=args.dynamics, friction_scale=args.friction_scale, push_velocity=args.push_velocity,
            end_to_end=args.end_to_end, mask_depth=args.mask_depth, save_trace=args.save_trace,
            open_lane=args.open_lane, sensors_only=args.sensors_only, push_profile=args.push_profile,
            estimated_state=args.estimated_state)
        results.append(dict(trial=i, **json.loads((folder / "summary.json").read_text(encoding="utf-8"))))
        with (args.output / "episodes.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)
    count = sum(r["status"] == "success" for r in results)
    print(f"{args.course}: {count}/{len(results)} successes")
    if args.require_push or args.push_profile != "default":
        count = sum(r["post_push_success"] is True for r in results)
        print(f"Completed after push: {count}/{len(results)}")
    sys.exit(0 if count == len(results) else 1)
