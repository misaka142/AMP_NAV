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
from che_lab.core.x2_transfer import PROFILES, TransferNoise
from che_lab.core.x2_door import (DOOR_WIDTH, DOOR_THICKNESS, DOOR_SECONDS, WALL_HEIGHT,
                                 WALL_SPAN, door_progress)
from che_lab.core.x2_beam import (
    BEAM_SECONDS, BEAM_SIZE, HEAD_RADIUS, LOOK_UP, beam_commands, beam_progress,
)
from che_lab.core.obs_builder import build_obs_posture_5d_np, projected_gravity_from_quat_np
from che_lab.core.perception import quat_wxyz_to_yaw_np
from che_lab.core.x2_nav import (
    CAMERA, DT, POST_SIZE, VISION_PERIOD, Approach, DepthStream, StopMeter, applied_action,
    course_layout, student_state, with_course_heading,
)
from rsl_rl_amp.modules.nav_gtrxl import navigation_model


class OnnxStudent:
    """Single-stream inference with explicit state. Never load the training model."""

    def __init__(self, path, spec):
        import onnxruntime as ort
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.pitch = meta.get("head_pitch", 0.)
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
        self.cache = [np.zeros(v.shape, dtype=np.int64 if v.type == "tensor(int64)" else np.float32)
                      for v in self.session.get_inputs()[4:]]
        self.cache[self.names[4:].index("stamp")].fill(-1)
        self.first = True

    def __call__(self, obs, stream):
        values = [obs.numpy(), stream.image.numpy(), stream.stamp.numpy(), np.array([self.first])]
        action, *self.cache = self.session.run(None, dict(zip(self.names, values + self.cache)))
        self.first = False
        return torch.from_numpy(action), int(self.cache[self.names[4:].index("landmark")][0, 0])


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


@torch.no_grad()
def run(output, student=None, brake_at=.62, contact_time=None, *, layout=(3., 0., 0., 0., 0.),
        noise=False, seed=0, blind=False, course="straight", door_thickness=DOOR_THICKNESS,
        sim2real="off", blackout=None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    spec = get_embodiment_spec("x2", 29)
    gx, gy, start_yaw, px, py = map(float, layout[:5])
    boxes = ()
    beam = course == "beam"
    door = course == "door"
    mixed = course == "mixed"
    corridor = course in ("corridor", "mixed")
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
    if beam or corridor:
        if beam:
            bx, bottom = px, py
        boxes += (ObstacleBox("beam", (bx, 0., bottom + BEAM_SIZE[2] / 2.), tuple(s / 2 for s in BEAM_SIZE)),)
    if course == "pillar" or corridor:
        boxes += (ObstacleBox("post", (px, py, .81), tuple(s / 2 for s in POST_SIZE)),)
    if mixed and layout[9]:
        boxes += (ObstacleBox("repeat", (layout[9], layout[10], .81), tuple(s / 2 for s in POST_SIZE)),)
    scenario = NavigationScenario(course, (0., 0.), (gx, gy), boxes)
    model, data, scenario = build_arena_mjcf("x2", scenario, sim_dt=.002,
                                             head_guard_radius=HEAD_RADIUS if beam or door or corridor else None)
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
    pitch = LOOK_UP if beam else 0.
    if student and Path(student).suffix == ".onnx":
        onnx = OnnxStudent(Path(student), spec)
        pitch = onnx.pitch
    elif student:
        saved = torch.load(student, map_location="cpu", weights_only=True)
        pitch = saved["meta"].get("head_pitch", 0.)
        net = navigation_model(saved).eval()
        net.load_state_dict(saved["model"])
        memory = net.initial(1)
    else:
        teacher, _ = load_teacher()
    head_target = np.array([pitch if name == "head_pitch_joint" else 0. for name in spec.extra_locked_joints])
    data.qpos[hq] = head_target
    mujoco.mj_forward(model, data)
    previous = batch([0., 0., start_yaw])
    last = torch.zeros(1, 29)
    plan = Approach(1, "cpu", brake_at)
    stream = DepthStream(1, "cpu") if noise else DepthStream(1, "cpu", dropout=0., holes=0.)
    perturb = TransferNoise(sim2real, 1, "cpu", seed) if sim2real != "off" else None
    origin = torch.zeros(1, 2)
    friction = strength = 1.
    if perturb:
        stream = DepthStream(1, "cpu", perturb.delay, perturb.dropout, perturb.holes)
        u, v_motor = np.random.default_rng(seed+1103).uniform(-1.,1.,2)
        friction = 1. + .12 * perturb.scale * u
        strength = 1. + .025 * perturb.scale * v_motor
        model.geom_friction[:, 0] *= friction
    meter = StopMeter(1, "cpu")
    goal = batch(scenario.goal_xy)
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
    delivered = []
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
        if t % VISION_PERIOD == stream.delay:
            delivered.append(stream.image[0,0,4:44].numpy()*CAMERA.far)
        obs = student_state(batch(data.qvel[3:6]), batch(gravity), batch(data.qpos[2]),
                            batch(data.qpos[q] - spec.default_active_pos), batch(data.qvel[v]),
                            last, goal, pose, previous, age)
        if perturb:
            perturb.state(obs)
        if stream.stamp.item() > stamp.item():
            previous = pose
        start = perf_counter()
        if onnx:
            raw, bypass = onnx(with_course_heading(obs, pose[:, 2] - start_yaw), stream)
        elif student:
            image = stream.image if stream.stamp.item() > stamp.item() else None
            raw, _, memory = net(with_course_heading(obs, pose[:, 2] - start_yaw), image, stream.stamp, memory)
            bypass = int(memory.landmark[0, 0])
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
        if perturb:
            last = perturb.actuate(last)
        target = spec.default_active_pos + spec.active_action_scale * last[0].numpy()
        for _ in range(10):
            torque = spec.stiffness_29 * (target - data.qpos[q]) - spec.damping_29 * data.qvel[v]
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
        plan.advance(distance)
        actual_yaw = quat_wxyz_to_yaw_np(data.qpos[3:7])
        dyaw = actual_yaw - yaw
        rate = np.arctan2(np.sin(dyaw), np.cos(dyaw)) / DT
        gz = projected_gravity_from_quat_np(data.qpos[3:7])[2]
        fallen = (gz > -.35 or data.qpos[2] < .28)
        upright = gz < -.95 and data.qpos[2] >= .58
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
        if beam:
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
                         tilt_x=gravity[0], ankle_pitch_l=target[4], ankle_pitch_r=target[10]))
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
            status = "collision" if collision else "fall" if fallen else "early_turn" if early else "success"
            break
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
    if perturb:
        summary.update(sim2real=sim2real, delay_s=stream.delay*DT, dropout=stream.dropout, holes=stream.holes,
                       calibration=perturb.params[0].tolist(), friction_scale=friction, motor_strength=strength,
                       blackout_s=blackout)
    if beam:
        summary.update(beam_x=summary.pop("post_x"), beam_bottom=summary.pop("post_y"),
                       landmark=summary.pop("bypass"), pitch=pitch, contact_link=contact_link,
                       under_beam=bool(entered[0]), cleared=cleared,
                       min_pelvis_m=min(r["height"] for r in rows), final_pelvis_m=rows[-1]["height"],
                       min_head_gap_m=head_gap if np.isfinite(head_gap) else None)
        summary.pop("min_link_origin_gap_m")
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
                       **({} if mixed else milestones([r["stage"] for r in rows], [r["bypass"] for r in rows])))
        if mixed:
            summary.update(route=route_name(layout), door_y=cy, repeat_x=float(layout[9]), repeat_y=float(layout[10]))
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary, flush=True)
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", type=Path, help="Nav student .pt or .onnx, otherwise run the pinned teacher")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--course", choices=("straight", "turn", "pillar", "beam", "door", "corridor", "mixed"), default="straight")
    parser.add_argument("--sim2real", choices=("off", *PROFILES), default="off")
    parser.add_argument("--blackout", type=float, help="Disable depth after this many seconds")
    parser.add_argument("--door_thickness", type=float, default=DOOR_THICKNESS)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", action="store_true", help="Same depth holes and dropout as training")
    parser.add_argument("--blind", action="store_true", help="Control group with no usable depth")
    parser.add_argument("--brake_at", type=float, default=.62)
    parser.add_argument("--contact_time", type=float, help="Override positive MuJoCo solref time constant (s)")
    args = parser.parse_args()
    if args.trials < 1 or args.seed < 0:
        parser.error("Use at least one trial and a nonnegative seed")
    if not args.student and args.course not in ("straight", "beam"):
        parser.error("The frozen teacher supports straight and beam")
    results = []
    for i, layout in enumerate(course_layout(args.course, args.trials, args.seed)):
        folder = args.output if args.trials == 1 else args.output / f"trial_{i:03d}"
        run(folder, args.student, args.brake_at, args.contact_time, layout=layout,
            noise=args.noise, blind=args.blind, seed=args.seed + i, course=args.course,
            door_thickness=args.door_thickness, sim2real=args.sim2real, blackout=args.blackout)
        results.append(dict(trial=i, **json.loads((folder / "summary.json").read_text(encoding="utf-8"))))
        with (args.output / "episodes.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)
    count = sum(r["status"] == "success" for r in results)
    print(f"{args.course}: {count}/{len(results)} successes")
    sys.exit(0 if count == len(results) else 1)
