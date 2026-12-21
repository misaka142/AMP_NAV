"""500 Hz flat-course physics check for Posture-v2 teacher or a distilled X2 navigation student."""
import argparse
import csv
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for pkg in ("che_lab", "beyondAMP", "rsl_rl_amp"):
    sys.path.insert(0, str(ROOT / "source" / pkg))

from che_lab.core.embodiment import get_embodiment_spec
from che_lab.core.mjcf_builder import build_arena_mjcf, get_mujoco_joint_bindings
from che_lab.core.nav_teacher import load_teacher
from che_lab.core.obs_builder import build_obs_posture_5d_np, projected_gravity_from_quat_np
from che_lab.core.perception import quat_wxyz_to_yaw_np
from che_lab.core.x2_nav import (
    CAMERA, DT, VISION_PERIOD, Approach, DepthStream, StopMeter, applied_action, student_state, with_course_heading,
)
from rsl_rl_amp.modules.nav_gtrxl import navigation_model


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
def run(output, student=None, brake_at=.62, contact_time=None):
    torch.set_num_threads(1)
    spec = get_embodiment_spec("x2", 29)
    model, data, scenario = build_arena_mjcf("x2", "empty", sim_dt=.002)
    if contact_time is not None:
        if not np.isfinite(contact_time) or contact_time < 2 * model.opt.timestep:
            raise ValueError("Contact time must span at least two simulation steps")
        model.geom_solref[:, 0] = contact_time
        mujoco.mj_forward(model, data)
    q, v, motors = get_mujoco_joint_bindings(model, spec.active_joint_names)
    hq, hv, hm = get_mujoco_joint_bindings(model, spec.extra_locked_joints)
    if student:
        saved = torch.load(student, map_location="cpu", weights_only=True)
        net = navigation_model(saved).eval()
        net.load_state_dict(saved["model"])
        memory = net.initial(1)
    else:
        teacher, _ = load_teacher()
    previous = torch.zeros(1, 3)
    last = torch.zeros(1, 29)
    plan = Approach(1, "cpu", brake_at)
    stream = DepthStream(1, "cpu", dropout=0., holes=0.)
    meter = StopMeter(1, "cpu")
    goal = batch(scenario.goal_xy)
    output.mkdir(parents=True, exist_ok=True)
    rows, images, poses = [], [], []
    status = "timeout"
    for t in range(800):
        xy = data.qpos[:2]
        yaw = quat_wxyz_to_yaw_np(data.qpos[3:7])
        gravity = projected_gravity_from_quat_np(data.qpos[3:7])
        pose = batch([*xy, yaw])
        capture = head_depth(model, data) if t % VISION_PERIOD == 0 else None
        if capture is not None:
            images.append(capture.numpy()[0])
            poses.append(data.qpos.copy())
        stamp = stream.stamp.clone()
        age = stream.update(t, capture)
        obs = student_state(batch(data.qvel[3:6]), batch(gravity), batch(data.qpos[2]),
                            batch(data.qpos[q] - spec.default_active_pos), batch(data.qvel[v]),
                            last, goal, pose, previous, age)
        if stream.stamp.item() > stamp.item():
            previous = pose
        if student:
            image = stream.image if stream.stamp.item() > stamp.item() else None
            raw, _, memory = net(with_course_heading(obs, pose[:, 2]), image, stream.stamp, memory)
        else:
            x = build_obs_posture_5d_np(spec, data.qvel[3:6], gravity, data.qpos[2],
                                        plan.commands()[0].numpy(), data.qpos[q], data.qvel[v],
                                        last[0].numpy(), height_error=True, heading_error=yaw)
            raw = teacher(batch(x).clamp(-500, 500))
        last = applied_action(raw, batch(spec.active_action_scale))
        target = spec.default_active_pos + spec.active_action_scale * last[0].numpy()
        for _ in range(10):
            torque = spec.stiffness_29 * (target - data.qpos[q]) - spec.damping_29 * data.qvel[v]
            data.ctrl[motors] = np.clip(torque, -spec.effort_limit_29, spec.effort_limit_29)
            data.ctrl[hm] = np.clip(-25 * data.qpos[hq] - 2 * data.qvel[hv], -2.6, 2.6)
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        distance = (goal - batch(data.qpos[:2])).norm(dim=1)
        plan.advance(distance)
        dyaw = quat_wxyz_to_yaw_np(data.qpos[3:7]) - yaw
        rate = np.arctan2(np.sin(dyaw), np.cos(dyaw)) / DT
        gz = projected_gravity_from_quat_np(data.qpos[3:7])[2]
        fallen = (gz > -.35 or data.qpos[2] < .28)
        upright = gz < -.95 and data.qpos[2] >= .58
        _, success = meter.update(distance, batch(data.qvel[:2]), batch(rate), torch.tensor([bool(upright)]),
                                  torch.tensor([bool(fallen) or t == 799]))
        rows.append(dict(tick=t, depth_tick=int(stream.stamp), valid=float(stream.image[:, 1].mean()),
                         x=data.qpos[0], y=data.qpos[1], height=data.qpos[2], distance=float(distance),
                         speed=np.linalg.norm(data.qvel[:2]), yaw_rate=rate, held=int(meter.held)))
        if fallen or success.item():
            status = "fall" if fallen else "success"
            break
    with (output / "episode.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(output / "depth.npz", depth_m=np.stack(images), qpos=np.stack(poses),
                        period=VISION_PERIOD)
    summary = dict(status=status, controller=str(student or "Posture-v2/2500"), brake_at=brake_at,
                   contact_time_override=contact_time, simulation_dt=model.opt.timestep,
                   duration_s=len(rows) * DT, min_error_m=min(r["distance"] for r in rows),
                   final_error_m=rows[-1]["distance"], held_s=rows[-1]["held"] * DT)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", type=Path, help="Nav student .pt, otherwise run the pinned teacher")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--brake_at", type=float, default=.62)
    parser.add_argument("--contact_time", type=float, help="Override positive MuJoCo solref time constant (s)")
    args = parser.parse_args()
    sys.exit(0 if run(args.output, args.student, args.brake_at, args.contact_time) == "success" else 1)
