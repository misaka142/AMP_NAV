"""Generate the contact-constrained 50 Hz X2 AMP bank in a fresh directory."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/che_lab"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from che_lab.core.embodiment import get_embodiment_spec, retarget_g1_to_x2_canonical
from che_lab.core.kinematic_gait import compute_upper_body_pose
from x2_dynamics import DT, X2Dynamics, gradient

PAD = 75


@dataclass(frozen=True)
class Clip:
    name: str
    vx: float = 0.0
    vy: float = 0.0
    turn: float = 0.0
    height: float = 0.635
    period: int = 19  # control frames between alternate landings
    steps: int = 16
    transition: bool = False
    mocap: bool = False


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t**3 * (10 + t * (-15 + 6 * t))


def mocap_data(path, spec, phase):
    """Keep gesture, cadence variations and root orientation from the G1 source."""
    with np.load(path, allow_pickle=False) as a:
        feet = [list(a["body_names"]).index(f) for f in spec.foot_body_names]
        z = a["body_pos_w"][:, feet, 2]
        peaks = sorted(
            (i, j) for j in range(2) for i in find_peaks(z[:, j], distance=45, prominence=0.065)[0]
        )
        if len(peaks) < 6 or [j for _, j in peaks[:6]] != [0, 1, 0, 1, 0, 1]:
            raise ValueError("Expected alternating G1 walking cycles after the lead-in")
        idx = [i for i, _ in peaks[:6]]
        # Compress the six steady walking steps to the X2 cadence while retaining
        # measured left/right timing and lift differences. Ignore the standing lead-in.
        source = idx[0] + (phase - 0.5) * (idx[-1] - idx[0]) / 5
        landmarks = [idx[0] - 4 * (idx[1] - idx[0]), *idx, idx[-1] + 4 * (idx[-1] - idx[-2])]
        phase = np.interp(source, landmarks, [-3.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 9.5])
        heights = np.array([z[i, j] for i, j in peaks[:6]])
        lift = 0.045 * heights[np.floor(phase).astype(int).clip(0, 5)] / heights.mean()

        def sample(x):
            return np.column_stack(
                [np.interp(source, np.arange(len(y)), y) for y in gaussian_filter1d(x, 2, axis=0).T]
            )

        perm = [list(a["joint_names"]).index(n) for n in spec.canonical_joint_names]
        joints, pos, quat = retarget_g1_to_x2_canonical(
            sample(a["joint_pos"][:, perm]), sample(a["root_pos_w"]), sample(a["root_quat_w"])
        )
    return phase, lift, joints, pos, Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_euler("xyz")


def plan(clip, dyn, source):
    spec = dyn.spec
    side = clip.vy != 0
    crouch = clip.height <= 0.52
    n = clip.period * clip.steps
    frame = np.arange(-PAD, n + PAD)
    phase = frame / clip.period
    lift = 0.035 if side else 0.043
    if clip.mocap:
        phase, lift, joints, pos, rpy = mocap_data(source, spec, phase)
    act = (
        smooth((frame / n - 0.10) / 0.26) * smooth((0.90 - frame / n) / 0.26)
        if clip.transition
        else np.ones(len(frame))
    )
    depth = act if crouch else np.zeros(len(frame))
    roll, pitch, yaw = (
        np.zeros(len(frame)),
        (0.450 + (clip.height - 0.46) * 1.1) * depth,
        frame * DT * clip.turn,
    )
    h = 0.635 + (clip.height - 0.635) * act
    stride = clip.vx * DT * clip.period
    lateral = clip.vy * DT * clip.period
    if side and clip.transition:
        # Continuous progress along a rounded corner with no jumps in planted targets.
        velocity = np.column_stack([clip.vx * (1 - act), clip.vy * act])
        route = np.cumsum(velocity, axis=0) * DT
    # Foot placements at the midpoint of stance in a constant-twist path.
    width = 0.119 if not side else 0.139

    def station(k):
        theta = k * DT * clip.period * clip.turn
        if side and clip.transition:
            x, y = [np.interp(k, phase, component) for component in route.T]
        elif clip.turn:
            x = clip.vx * np.sin(theta) / clip.turn
            y = clip.vx * (1 - np.cos(theta)) / clip.turn
        else:
            x, y = k * stride, k * lateral
        return np.stack([x, y], -1), theta

    def foot(k):
        xy, theta = station(k)
        sign = np.where(np.floor(k).astype(int) % 2 == 0, -1.0, 1.0)
        xy += np.column_stack([-np.sin(theta), np.cos(theta)]) * (sign * width)[:, None]
        return np.column_stack([xy, theta])

    i = np.floor(phase)
    u = phase - i
    ds = 0.145 if crouch else 0.24
    t = np.clip((u - ds / 2) / (1 - ds), 0.0, 1.0)
    swing = i.astype(int) % 2
    stance = foot(i + 0.5)
    start, end = foot(i - 0.5), foot(i + 1.5)
    progress = 0.5 * (smooth(t) + t * t * (3 - 2 * t)) if crouch else smooth(t)
    moving = start + progress[:, None] * (end - start)
    feet = np.where((swing == 0)[:, None, None], np.stack([moving, stance], 1), np.stack([stance, moving], 1))
    target = np.zeros_like(feet)
    target[:, :, :2] = feet[:, :, :2]
    target[:, :, 2] = dyn.height
    target[np.arange(len(i)), swing, 2] += (lift - 0.017 * depth) * (4 * t * (1 - t)) ** 3
    orientation = Rotation.from_euler("z", feet[:, :, 2].ravel()).as_matrix().reshape(len(i), 2, 3, 3)
    # Transfer load between planted feet during double support only.
    mix = smooth((u - 1 + ds / 2) / ds) - smooth((ds / 2 - u) / ds)
    adjacent = np.where((u < 0.5)[:, None], start, end)

    def center(p):
        return p[:, :2] + (0.025 - (0.005 - 0.15 * (clip.height - 0.46)) * depth)[:, None] * np.column_stack(
            [np.cos(p[:, 2]), np.sin(p[:, 2])]
        )

    pressure = center(stance) + abs(mix[:, None]) * (center(adjacent) - center(stance))
    q = np.zeros((len(i), dyn.m.nq))
    q[:, :2] = station(phase)[0]
    q[:, 0] -= 0.10 * depth
    arms = np.array(
        [
            compute_upper_body_pose(spec, ca, side * blend, -np.cos(np.pi * p) * np.sign(clip.vx))
            for ca, p, blend in zip(depth, phase, act)
        ]
    )
    # Additional waist bend and counterbalance in crouch (waist, shoulders, elbows).
    arms[:, 2] += 0.032 * depth
    arms[:, [3, 10]] += 0.09 * depth[:, None]
    arms[:, [6, 13]] += 0.03 * depth[:, None]
    if clip.mocap:
        arms = joints[:, 12:]
        roll, pitch, yaw = (0.55 * rpy).T
        h += 0.3 * (pos[:, 2] - pos[:, 2].mean())
    q[:, 2] = h
    q[:, 3:7] = Rotation.from_euler("xyz", np.column_stack([roll, pitch, yaw])).as_quat()[:, [3, 0, 1, 2]]
    q[:, dyn.addr] = spec.default_active_pos
    q[:, dyn.addr[12:]] = arms
    for k in [0, 6]:
        q[:, dyn.addr[k : k + 6]] += depth[:, None] * np.array([-0.95, 0, 0, 0.94, -0.30, 0])
    err, residual = dyn.fit(q, target, orientation, pressure)
    return q, target, act, err, residual


def support_margin(centers, rotations, contact, zmp):
    """Distance to edges of the support hull of conservative flat sole rectangles."""
    from scipy.spatial import ConvexHull

    corners = np.array([[-0.05, -0.05], [-0.05, 0.05], [0.11, 0.05], [0.11, -0.05]])
    xy = centers[:, :, None, :2] + corners @ rotations[:, :, :2, :2].swapaxes(-1, -2)
    margin = np.empty(len(zmp))
    for i in range(len(zmp)):
        hull = ConvexHull(xy[i, contact[i]].reshape(-1, 2))
        margin[i] = -(hull.equations[:, :2] @ zmp[i] + hull.equations[:, 2]).max()
    return margin


def bake(clip, dyn, source):
    spec = dyn.spec
    q, target, act, err, residual = plan(clip, dyn, source)
    q[:, :2] -= q[PAD, :2].copy()
    contacts = target[:, :, 2] <= dyn.height + 1.0e-9
    zmp, force, pos, quat, loads, pd = dyn.dynamics(q, contacts)
    keep = slice(PAD, -PAD)
    pos, quat, q, zmp, force, act = [x[keep] for x in (pos, quat, q, zmp, force, act)]
    names = [dyn.m.body(j).name for j in range(1, dyn.m.nbody)]
    feet = [names.index(name) for name in spec.foot_body_names]
    contacts = contacts[keep]
    max_pd = np.max(abs(pd[keep]))
    effort = np.max(abs(loads[keep] / spec.effort_limit_29))
    r = Rotation.from_quat(quat[:, feet][:, :, [1, 2, 3, 0]].reshape(-1, 4))
    foot_rot = r.as_matrix().reshape(len(q), 2, 3, 3)
    foot_pos = pos[:, feet]
    margin = support_margin(foot_pos, foot_rot, contacts, zmp)
    joint = q[:, dyn.addr].astype(np.float32)
    joint_vel = gradient(joint)
    angle = np.max(abs((joint - spec.default_active_pos) / spec.active_action_scale))
    tor = names.index(spec.anchor_body_name)
    head = pos[:, tor] + Rotation.from_quat(quat[:, tor][:, [1, 2, 3, 0]]).apply([0.02, 0, 0.485])
    slip = np.linalg.norm(np.diff(foot_pos, axis=0), axis=-1)[contacts[1:] & contacts[:-1]] / DT
    points = foot_pos[:, :, None] + dyn.soles @ foot_rot.swapaxes(-1, -2)
    gap = abs(points[:, :, :, 2].min(axis=(1, 2)))
    pos = pos.astype(np.float32)
    quat = quat.astype(np.float32)
    lin = gradient(pos)
    # Match the world angular velocity convention of MotionDataset.
    body_rot = Rotation.from_quat(quat[:, :, [1, 2, 3, 0]].reshape(-1, 4))
    b = len(names)
    rates = (body_rot[b:] * body_rot[:-b].inv()).as_rotvec().reshape(len(q) - 1, b, 3) / DT
    ang = np.concatenate([rates, rates[-1:]]).astype(np.float32)
    root = Rotation.from_quat(quat[:, 0][:, [1, 2, 3, 0]])
    vb = root.inv().apply(lin[:, 0])
    wz = root.inv().apply(ang[:, 0])[:, 2]
    # The existing posture task tracks velocity in the pitched pelvis frame.
    pid = np.zeros(len(q), dtype=np.int64)
    if clip.height <= 0.52:
        # Keep transitional heights above the crouch command band out of class 1.
        pid[pos[:, 0, 2] <= 0.52] = 1
    if clip.vy:
        pid[act >= 0.7] = 2
    command = np.zeros((len(q), 5), np.float32)
    command[:, 4] = pid
    command[:, 3] = np.where(pid == 1, pos[:, 0, 2], spec.nominal_pelvis_z)
    command[:, 0] = clip.vx * np.cos(root.as_euler("xyz")[:, 1])
    command[:, 1] = clip.vy * act
    if clip.vy and clip.transition:
        command[:, 0] *= 1 - act
        # Training has a small gap between upright and side command ranges.
        command[:, 1] = np.sign(clip.vy) * np.where(
            pid == 2, np.maximum(abs(command[:, 1]), 0.22), np.minimum(abs(command[:, 1]), 0.20)
        )
    command[:, 2] = clip.turn
    stats = dict(
        frames=len(q),
        fit_residual_mm=1000 * residual,
        max_pd_action=max_pd,
        max_torque_fraction=effort,
        single_pct=100 * np.mean(contacts.sum(1) == 1),
        min_support_mm=1000 * margin.min(),
        max_gap_mm=1000 * gap.max(),
        slip_mps=slip.max(),
        max_action=float(angle),
        max_joint_speed=float(abs(joint_vel).max()),
        height_min=float(pos[:, 0, 2].min()),
        height_max=float(pos[:, 0, 2].max()),
        estimated_head_max=head[:, 2].max(),
        mu_required=(np.linalg.norm(force[:, :2], axis=1) / force[:, 2]).max(),
        mean_vx=vb[:, 0].mean(),
        mean_vy=vb[:, 1].mean(),
        mean_wz=wz.mean(),
        cmd_vx=float(command[:, 0].mean()),
        cmd_vy=float(command[:, 1].mean()),
        cmd_wz=clip.turn,
    )
    checks = {
        "ik": err < 1e-6,
        "torque": effort < 1.0,
        "PD": max_pd < 6.0,
        "ground": gap.max() < 1.0e-5,
        "support": margin.min() > 0.003,
        "load": force[:, 2].min() > 0 and stats["mu_required"] < 0.8,
        "limits": np.all(joint >= spec.joint_lower_29) and np.all(joint <= spec.joint_upper_29),
        "action": angle <= 6,
        "velocity": np.all(abs(joint_vel) <= np.minimum(dyn.vel_limit, 25)),
        "slip": slip.max() < 1.0e-4,
        "contact": contacts.any(1).all() and (contacts.sum(1) == 1).mean() > 0.5,
        "speed": np.max(abs(np.array([*vb[:, :2].mean(0), wz.mean()]) - command[:, :3].mean(0))) < 0.05,
    }
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise ValueError(f"{clip.name}: {failed}, IK={err}, {stats}")
    payload = dict(
        fps=np.array([50], dtype=np.int64),
        joint_names=np.array(spec.canonical_joint_names),
        body_names=np.array(names),
        joint_pos=joint,
        joint_vel=joint_vel,
        body_pos_w=pos,
        body_quat_w=quat,
        body_lin_vel_w=lin,
        body_ang_vel_w=ang,
        root_pos_w=pos[:, 0],
        root_quat_w=quat[:, 0],
        target_pelvis_z=pos[:, 0, 2],
        posture_id=pid,
        transition_mask=(act > 0) & (act < 1),
        commands_5d=command,
        foot_contact=contacts,
        support_margin_m=margin.astype(np.float32),
        zmp_xy=zmp.astype(np.float32),
    )
    return payload, stats


def clips():
    yield Clip("upright_walk_00", 0.44, period=23, steps=6, mocap=True)
    yield Clip("upright_walk_01", 0.50, turn=0.48)
    yield Clip("upright_walk_02", 0.50, turn=-0.48)
    for speed, period in [
        (0.20, 25),
        (0.35, 22),
        (0.50, 20),
        (0.65, 18),
        (0.73, 18),
        (-0.15, 24),
        (-0.24, 22),
    ]:
        direction = "forward" if speed > 0 else "backward"
        yield Clip(f"upright_{direction}_{round(abs(speed)*100):02}", speed, period=period)
    for sign, side in [(1, "left"), (-1, "right")]:
        yield Clip(f"upright_turn_{side}", 0.27, turn=sign * 0.30, period=22)
        yield Clip(f"sidestep_{side}", vy=sign * 0.30, period=20)
        yield Clip(f"sidestep_{side}_slow", vy=sign * 0.23, period=23)
        yield Clip(f"sidestep_{side}_fast", vy=sign * 0.38, period=17)
        yield Clip(f"side_transition_{side}", 0.30, vy=sign * 0.30, period=20, steps=24, transition=True)
    yield Clip("crouch_walk_deep", 0.25, height=0.46)
    yield Clip("crouch_walk_low", 0.28, height=0.475, period=20)
    yield Clip("crouch_walk_normal", 0.32, height=0.495)
    yield Clip("crouch_walk_mid", 0.37, height=0.52, period=18)
    yield Clip("crouch_walk_fast", 0.42, height=0.52, period=18)
    yield Clip("crouch_walk_brisk", 0.52, height=0.52, period=16)
    yield Clip("crouch_transition", 0.28, height=0.475, steps=24, transition=True)
    yield Clip("crouch_transition_mid", 0.34, height=0.51, steps=24, transition=True)


def build(out, source):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a fresh staging directory: {out}")
    spec = get_embodiment_spec("x2")
    dyn = X2Dynamics(spec, ROOT / "descriptions/robots/x2_ultra/x2_ultra_simple_collision.urdf")
    out.mkdir(exist_ok=True, parents=True)
    report = {}
    for clip in clips():
        payload, stats = bake(clip, dyn, source)
        np.savez_compressed(out / (clip.name + ".npz"), **payload)
        report[clip.name] = stats
        print(
            f"{clip.name:28} {stats['frames']:4} frames, margin {stats['min_support_mm']:.1f} mm", flush=True
        )
    (out / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Fresh X2 staging directory")
    parser.add_argument("--source", type=Path, default=ROOT / "data/motions/g1/upright_walk_00.npz")
    args = parser.parse_args()
    build(args.out, args.source)
