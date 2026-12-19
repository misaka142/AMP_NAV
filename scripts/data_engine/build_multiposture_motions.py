"""Multi-Posture Obstacle-Avoidance Motion Engine for Unitree G1 & AgiBot Lingxi X2.

Builds `beyondAMP`-compatible 50Hz `.npz` reference motion libraries (`data/motions/g1/` and `data/motions/x2_ultra/`)
covering all three core navigation postures:
1. `upright` (`posture_id = 0`): natural omnidirectional walking & turning from retargeted `LAFAN1` human mocap
2. `crouch`  (`posture_id = 1`): medium & deep crouch-walking (`head_z < 0.93 m`) with foot-grounded MuJoCo FK
3. `sidestep`(`posture_id = 2`): left/right lateral crab-walking with tucked chest arms (`envelope_x < 0.28 m`)
4. Optional `--kimodo_dir`: ingests offline `nv-tlabs/kimodo` (`Kimodo-G1`) `.npz`/`.csv` clips into the same pipeline,
   and automatically retargets the entire library to AgiBot Lingxi X2 (`x2_ultra.xml`).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import mujoco
import numpy as np

CHE_ROOT = Path(__file__).resolve().parents[2]
CHE_LAB_SRC = CHE_ROOT / "source" / "che_lab"
if str(CHE_LAB_SRC) not in sys.path:
    sys.path.insert(0, str(CHE_LAB_SRC))

from che_lab.core.embodiment import (  # noqa: E402
    CANONICAL_29DOF_JOINTS,
    POSTURE_CROUCH,
    POSTURE_SIDESTEP,
    POSTURE_UPRIGHT,
    EmbodimentSpec,
    get_embodiment_spec,
    retarget_g1_to_x2_canonical,
)
from che_lab.core.kinematic_gait import FootPinnedKinematicGait, compute_foot_sole_min_z  # noqa: E402
from che_lab.core.mjcf_builder import build_arena_mjcf, get_mujoco_joint_bindings  # noqa: E402


def _quat_normalize_wxyz(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(n, 1e-8)


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def _quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] *= -1.0
    return out


def _compute_angular_vel_from_quats(quats_wxyz: np.ndarray, dt: float) -> np.ndarray:
    """Compute world-frame angular velocity `(T, ..., 3)` via finite quaternion differences."""
    T = quats_wxyz.shape[0]
    omega = np.zeros(quats_wxyz.shape[:-1] + (3,), dtype=np.float32)
    if T < 2:
        return omega
    q_curr = quats_wxyz[:-1]
    q_next = quats_wxyz[1:]
    # Ensure shortest hemisphere
    dot = np.sum(q_curr * q_next, axis=-1, keepdims=True)
    q_next = np.where(dot < 0.0, -q_next, q_next)
    dq = _quat_mul_wxyz(q_next, _quat_conj_wxyz(q_curr))
    sin_half = np.linalg.norm(dq[..., 1:], axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(sin_half, np.clip(dq[..., 0:1], -1.0, 1.0))
    axis = np.where(sin_half > 1e-7, dq[..., 1:] / np.maximum(sin_half, 1e-7), 0.0)
    omega[:-1] = (axis * (angle / dt)).astype(np.float32)
    omega[-1] = omega[-2]
    return omega


def _resample_sequence(root_pos: np.ndarray, root_quat_wxyz: np.ndarray, joint_pos: np.ndarray, fps_in: float, fps_out: float = 50.0):
    T_in = root_pos.shape[0]
    dur = (T_in - 1) / fps_in
    T_out = max(2, int(round(dur * fps_out)) + 1)
    t_in = np.linspace(0.0, dur, T_in)
    t_out = np.linspace(0.0, dur, T_out)

    pos_out = np.stack([np.interp(t_out, t_in, root_pos[:, d]) for d in range(3)], axis=-1).astype(np.float32)
    jnt_out = np.stack([np.interp(t_out, t_in, joint_pos[:, d]) for d in range(joint_pos.shape[1])], axis=-1).astype(np.float32)

    # Unwrap quaternion hemisphere signs before linear interpolation + normalization
    q_clean = root_quat_wxyz.copy()
    for i in range(1, T_in):
        if float(np.dot(q_clean[i - 1], q_clean[i])) < 0.0:
            q_clean[i:] *= -1.0
    q_out = np.stack([np.interp(t_out, t_in, q_clean[:, d]) for d in range(4)], axis=-1).astype(np.float32)
    q_out = _quat_normalize_wxyz(q_out)
    return pos_out, q_out, jnt_out


def load_lafan_g1_csv(csv_path: Path, start_frame: int = 60, num_frames: int = 240, fps_in: float = 30.0):
    """Load a retargeted G1 LAFAN1 CSV (`pos_xyz(3) + quat_xyzw(4) + joints_29(29)`) and resample to 50Hz."""
    raw = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)
    end_frame = min(raw.shape[0], start_frame + num_frames)
    seg = raw[start_frame:end_frame]
    root_pos = seg[:, 0:3].copy()
    root_pos[:, 0] -= root_pos[0, 0]
    root_pos[:, 1] -= root_pos[0, 1]
    quat_xyzw = seg[:, 3:7]
    quat_wxyz = np.stack([quat_xyzw[:, 3], quat_xyzw[:, 0], quat_xyzw[:, 1], quat_xyzw[:, 2]], axis=-1)
    quat_wxyz = _quat_normalize_wxyz(quat_wxyz)
    joints_29 = seg[:, 7:36].copy()
    # Regularize excessive actor arm-waving in raw LAFAN1 mocap into natural compact walking arm swing
    j_idx = {n: i for i, n in enumerate(CANONICAL_29DOF_JOINTS)}
    joints_29[:, j_idx["left_shoulder_roll_joint"]] = np.clip(joints_29[:, j_idx["left_shoulder_roll_joint"]], 0.06, 0.28)
    joints_29[:, j_idx["right_shoulder_roll_joint"]] = np.clip(joints_29[:, j_idx["right_shoulder_roll_joint"]], -0.28, -0.06)
    joints_29[:, j_idx["left_shoulder_pitch_joint"]] = np.clip(joints_29[:, j_idx["left_shoulder_pitch_joint"]], -0.35, 0.45)
    joints_29[:, j_idx["right_shoulder_pitch_joint"]] = np.clip(joints_29[:, j_idx["right_shoulder_pitch_joint"]], -0.35, 0.45)
    joints_29[:, j_idx["left_shoulder_yaw_joint"]] = np.clip(joints_29[:, j_idx["left_shoulder_yaw_joint"]], -0.25, 0.25)
    joints_29[:, j_idx["right_shoulder_yaw_joint"]] = np.clip(joints_29[:, j_idx["right_shoulder_yaw_joint"]], -0.25, 0.25)
    joints_29[:, j_idx["left_elbow_joint"]] = np.clip(joints_29[:, j_idx["left_elbow_joint"]], 0.35, 1.15)
    joints_29[:, j_idx["right_elbow_joint"]] = np.clip(joints_29[:, j_idx["right_elbow_joint"]], 0.35, 1.15)
    return _resample_sequence(root_pos, quat_wxyz, joints_29, fps_in=fps_in, fps_out=50.0)


def synthesize_periodic_upright_walk(spec: EmbodimentSpec, num_steps: int = 200, vx: float = 0.65) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fallback clean 50Hz upright walk generator if external LAFAN1 CSV directory is absent."""
    dt = 0.02
    t = np.arange(num_steps, dtype=np.float32) * dt
    freq = 1.25
    phase = 2.0 * math.pi * freq * t

    q = np.tile(spec.default_joint_pos_29[None, :], (num_steps, 1))
    j_idx = {n: i for i, n in enumerate(CANONICAL_29DOF_JOINTS)}
    s_l = np.sin(phase)
    s_r = np.sin(phase + math.pi)
    swing_l = np.maximum(0.0, s_l)
    swing_r = np.maximum(0.0, s_r)

    q[:, j_idx["left_hip_pitch_joint"]] += -0.28 * s_l - 0.14 * swing_l
    q[:, j_idx["right_hip_pitch_joint"]] += -0.28 * s_r - 0.14 * swing_r
    q[:, j_idx["left_knee_joint"]] += 0.36 * swing_l
    q[:, j_idx["right_knee_joint"]] += 0.36 * swing_r
    q[:, j_idx["left_ankle_pitch_joint"]] += 0.22 * s_l - 0.20 * swing_l
    q[:, j_idx["right_ankle_pitch_joint"]] += 0.22 * s_r - 0.20 * swing_r
    q[:, j_idx["left_shoulder_pitch_joint"]] += 0.22 * s_l
    q[:, j_idx["right_shoulder_pitch_joint"]] += 0.22 * s_r

    pos = np.zeros((num_steps, 3), dtype=np.float32)
    pos[:, 0] = vx * t
    pos[:, 1] = 0.018 * np.cos(phase)
    pos[:, 2] = spec.nominal_pelvis_z
    quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (num_steps, 1))
    return pos, quat, q


def transform_to_crouch_walk(
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    base_q29: np.ndarray,
    spec: EmbodimentSpec,
    crouch_depth: float = 0.48,
    transition_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Morph an upright walking sequence into a balanced low-headroom crouch walk (or upright->crouch->upright transition)."""
    T = base_q29.shape[0]
    q = base_q29.copy()
    pos = base_pos.copy()
    quat = base_quat.copy()
    j_idx = {n: i for i, n in enumerate(CANONICAL_29DOF_JOINTS)}

    if transition_only:
        # Smooth C1 cosine envelope: upright -> deep crouch hold -> upright
        u = np.linspace(0.0, 1.0, T, dtype=np.float32)
        alpha = np.where(
            u < 0.25,
            0.5 * (1.0 - np.cos(math.pi * u / 0.25)),
            np.where(u > 0.75, 0.5 * (1.0 - np.cos(math.pi * (1.0 - u) / 0.25)), 1.0),
        ).astype(np.float32)
    else:
        alpha = np.ones(T, dtype=np.float32)

    # Slow horizontal stride velocity moderately during deep crouch for physical torque feasibility
    vel_xy = np.gradient(pos[:, :2], axis=0)
    scale_v = 1.0 - 0.32 * alpha[:, None]
    pos[:, :2] = pos[0:1, :2] + np.cumsum(vel_xy * scale_v, axis=0)

    dc = crouch_depth * alpha
    # Tilt floating pelvis forward (~0.30 rad at deep crouch) so CoM stays centered over feet & head ducks under low beams!
    pitch_half = 0.5 * (0.52 * dc)
    q_pitch = np.stack(
        [np.cos(pitch_half), np.zeros_like(pitch_half), np.sin(pitch_half), np.zeros_like(pitch_half)],
        axis=-1,
    ).astype(np.float32)
    quat = _quat_normalize_wxyz(_quat_mul_wxyz(quat, q_pitch))

    # Coupled kinematic crouch: deep hip & knee flexion + ankle dorsiflexion + waist forward pitch
    q[:, j_idx["left_hip_pitch_joint"]] -= 1.45 * dc
    q[:, j_idx["right_hip_pitch_joint"]] -= 1.45 * dc
    q[:, j_idx["left_knee_joint"]] += 1.85 * dc
    q[:, j_idx["right_knee_joint"]] += 1.85 * dc
    q[:, j_idx["left_ankle_pitch_joint"]] -= 0.62 * dc
    q[:, j_idx["right_ankle_pitch_joint"]] -= 0.62 * dc
    q[:, j_idx["waist_pitch_joint"]] += 0.48 * dc

    # Compact guard arms near ribs while crouching
    q[:, j_idx["left_shoulder_pitch_joint"]] = (1.0 - alpha) * q[:, j_idx["left_shoulder_pitch_joint"]] + alpha * (-0.20)
    q[:, j_idx["right_shoulder_pitch_joint"]] = (1.0 - alpha) * q[:, j_idx["right_shoulder_pitch_joint"]] + alpha * (-0.20)
    q[:, j_idx["left_shoulder_roll_joint"]] = (1.0 - alpha) * q[:, j_idx["left_shoulder_roll_joint"]] + alpha * 0.14
    q[:, j_idx["right_shoulder_roll_joint"]] = (1.0 - alpha) * q[:, j_idx["right_shoulder_roll_joint"]] + alpha * (-0.14)
    q[:, j_idx["left_elbow_joint"]] = (1.0 - alpha) * q[:, j_idx["left_elbow_joint"]] + alpha * (-0.15)
    q[:, j_idx["right_elbow_joint"]] = (1.0 - alpha) * q[:, j_idx["right_elbow_joint"]] + alpha * (-0.15)

    q = np.clip(q, spec.joint_lower_29 + 0.03, spec.joint_upper_29 - 0.03)
    return pos, quat, q


def synthesize_sidestep_narrow(
    spec: EmbodimentSpec,
    num_steps: int = 200,
    vy: float = 0.36,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize narrow-corridor lateral crab-walk (`vy != 0`) with arms tucked tightly against chest."""
    dt = 0.02
    t = np.arange(num_steps, dtype=np.float32) * dt
    freq = 1.20
    phase = 2.0 * math.pi * freq * t

    q = np.tile(spec.default_joint_pos_29[None, :], (num_steps, 1))
    j_idx = {n: i for i, n in enumerate(CANONICAL_29DOF_JOINTS)}

    # Alternating lateral hip abduction/adduction + swing knee clearance
    swing_l = np.maximum(0.0, np.sin(phase))
    swing_r = np.maximum(0.0, np.sin(phase + math.pi))
    abduct = 0.14 * np.sin(phase)

    q[:, j_idx["left_hip_roll_joint"]] += np.maximum(-0.04, abduct + 0.10 * swing_l)
    q[:, j_idx["right_hip_roll_joint"]] += np.minimum(0.04, abduct - 0.10 * swing_r)
    q[:, j_idx["left_ankle_roll_joint"]] -= 0.65 * q[:, j_idx["left_hip_roll_joint"]]
    q[:, j_idx["right_ankle_roll_joint"]] -= 0.65 * q[:, j_idx["right_hip_roll_joint"]]

    # Slight athletic crouch for lateral stability + foot swing clearance
    q[:, j_idx["left_hip_pitch_joint"]] += -0.06 - 0.16 * swing_l
    q[:, j_idx["right_hip_pitch_joint"]] += -0.06 - 0.16 * swing_r
    q[:, j_idx["left_knee_joint"]] += 0.12 + 0.34 * swing_l
    q[:, j_idx["right_knee_joint"]] += 0.12 + 0.34 * swing_r
    q[:, j_idx["left_ankle_pitch_joint"]] += -0.06 - 0.18 * swing_l
    q[:, j_idx["right_ankle_pitch_joint"]] += -0.06 - 0.18 * swing_r

    # Arms hanging vertically along lateral thighs (`Y_body`) so front-to-back chest thickness (`X_body`)
    # stays minimal (< 0.24m) when turned 90 degrees inside a narrow doorway!
    q[:, j_idx["left_shoulder_pitch_joint"]] = 0.02
    q[:, j_idx["right_shoulder_pitch_joint"]] = 0.02
    q[:, j_idx["left_shoulder_roll_joint"]] = 0.14
    q[:, j_idx["right_shoulder_roll_joint"]] = -0.14
    q[:, j_idx["left_shoulder_yaw_joint"]] = 0.0
    q[:, j_idx["right_shoulder_yaw_joint"]] = 0.0
    q[:, j_idx["left_elbow_joint"]] = 1.35 if spec.robot_name == "g1" else -0.22
    q[:, j_idx["right_elbow_joint"]] = 1.35 if spec.robot_name == "g1" else -0.22

    q = np.clip(q, spec.joint_lower_29 + 0.03, spec.joint_upper_29 - 0.03)

    pos = np.zeros((num_steps, 3), dtype=np.float32)
    pos[:, 0] = 0.0
    pos[:, 1] = vy * t
    pos[:, 2] = spec.nominal_pelvis_z - 0.03
    quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (num_steps, 1))
    return pos, quat, q


def generate_ik_gait_clip(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: EmbodimentSpec,
    posture_id: int,
    num_steps: int = 300,
    vx: float = 0.0,
    vy: float = 0.0,
    wz: float = 0.0,
    crouch_depth: float = 1.0,
    transition_envelope: bool = False,
    wz_sin_amp: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a zero-skate, zero-penetration 50Hz clip directly on `model` via `FootPinnedKinematicGait`."""
    qpos_adrs, qvel_adrs, _ = get_mujoco_joint_bindings(model, spec.canonical_joint_names)
    init_posture = POSTURE_UPRIGHT if transition_envelope else posture_id
    gait = FootPinnedKinematicGait(
        model,
        data,
        spec,
        qpos_adrs,
        qvel_adrs,
        init_xy=(0.0, 0.0),
        init_yaw=0.0,
        init_posture=init_posture,
        crouch_depth=crouch_depth,
    )
    # Warm up 25 steps so walking cycle starts in steady-state gait rhythm
    for _ in range(25):
        gait.step(vx, vy, wz, init_posture, dt=0.02, crouch_override=(0.0 if transition_envelope else None))
    # Re-center horizontal start at origin while preserving exact foot offsets
    offset_xy = gait.pelvis_xy.copy()
    gait.pelvis_xy -= offset_xy
    gait.foot_pos[:, :2] -= offset_xy[None, :]
    gait.swing_start_xy -= offset_xy
    gait.swing_tgt_xy -= offset_xy

    root_pos = np.zeros((num_steps, 3), dtype=np.float32)
    root_quat = np.zeros((num_steps, 4), dtype=np.float32)
    joint_pos = np.zeros((num_steps, 29), dtype=np.float32)

    for t in range(num_steps):
        c_ov: float | None = None
        if transition_envelope:
            u = float(t) / float(max(1, num_steps - 1))
            if u < 0.25:
                c_ov = crouch_depth * 0.5 * (1.0 - math.cos(math.pi * u / 0.25))
            elif u > 0.75:
                c_ov = crouch_depth * 0.5 * (1.0 - math.cos(math.pi * (1.0 - u) / 0.25))
            else:
                c_ov = crouch_depth
        wz_t = wz + (wz_sin_amp * math.sin(2.0 * math.pi * float(t) / float(max(1, num_steps))) if wz_sin_amp != 0.0 else 0.0)
        gait.step(vx, vy, wz_t, posture_id, dt=0.02, crouch_override=c_ov)
        root_pos[t] = data.qpos[0:3].astype(np.float32)
        root_quat[t] = data.qpos[3:7].astype(np.float32)
        joint_pos[t] = data.qpos[qpos_adrs].astype(np.float32)

    return root_pos, root_quat, joint_pos


def bake_fk_and_ground_feet_mujoco(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: EmbodimentSpec,
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joint_pos_29: np.ndarray,
    posture_id: int,
    fps: int = 50,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Ground the exact lowest sole corner (heel/mid/toe) to `z = 0.0` at every frame and bake full kinematics."""
    dt = 1.0 / float(fps)
    T = joint_pos_29.shape[0]
    qpos_adrs, _, _ = get_mujoco_joint_bindings(model, spec.canonical_joint_names)

    # Identify foot & robot collision/body indices for exact ground anchoring and envelope measurement
    l_foot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.foot_body_names[0])
    r_foot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.foot_body_names[1])
    torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.anchor_body_name)
    assert l_foot_bid >= 0 and r_foot_bid >= 0 and torso_bid >= 0

    head_top_above_torso = 0.495 if spec.robot_name == "g1" else 0.485

    # Skip worldbody (body 0) so body list contains all articulated robot links
    body_ids = list(range(1, model.nbody))
    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) for bid in body_ids]
    B = len(body_ids)

    body_pos_w = np.zeros((T, B, 3), dtype=np.float32)
    body_quat_w = np.zeros((T, B, 4), dtype=np.float32)
    grounded_root_pos = root_pos.copy()

    max_head_z = 0.0
    min_head_z = 10.0
    max_ap_thickness = 0.0

    for t in range(T):
        mujoco.mj_resetData(model, data)
        data.qpos[0:3] = grounded_root_pos[t]
        data.qpos[3:7] = root_quat_wxyz[t]
        data.qpos[qpos_adrs] = joint_pos_29[t]
        for extra_jn in spec.extra_locked_joints:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, extra_jn)
            if jid >= 0:
                data.qpos[model.jnt_qposadr[jid]] = 0.0
        mujoco.mj_forward(model, data)

        # Anchor the exact lowest visual/collision sole point (toe/mid/heel across both feet) cleanly to z = 0.0
        sole_z, _, _ = compute_foot_sole_min_z(data, spec.robot_name, l_foot_bid, r_foot_bid)
        grounded_root_pos[t, 2] -= sole_z
        data.qpos[2] = grounded_root_pos[t, 2]
        mujoco.mj_forward(model, data)

        body_pos_w[t] = data.xpos[body_ids].astype(np.float32)
        body_quat_w[t] = data.xquat[body_ids].astype(np.float32)

        # Compute true world-space head top z using torso rotation matrix * local head apex vector (0, 0, head_top_above_torso)
        torso_rot = data.xmat[torso_bid].reshape(3, 3)
        head_apex_w = data.xpos[torso_bid] + torso_rot @ np.array([0.02, 0.0, head_top_above_torso])
        head_z = float(head_apex_w[2])
        max_head_z = max(max_head_z, head_z)
        min_head_z = min(min_head_z, head_z)

        rel_x = body_pos_w[t, :, 0] - grounded_root_pos[t, 0]
        ap_span = float(np.max(rel_x) - np.min(rel_x)) + 0.10
        max_ap_thickness = max(max_ap_thickness, ap_span)

    joint_vel_29 = np.gradient(joint_pos_29, dt, axis=0).astype(np.float32)
    body_lin_vel_w = np.gradient(body_pos_w, dt, axis=0).astype(np.float32)
    body_ang_vel_w = _compute_angular_vel_from_quats(body_quat_w, dt)

    payload = {
        "fps": np.array([fps], dtype=np.int64),
        "joint_pos": joint_pos_29.astype(np.float32),
        "joint_vel": joint_vel_29.astype(np.float32),
        "body_pos_w": body_pos_w,
        "body_quat_w": body_quat_w,
        "body_lin_vel_w": body_lin_vel_w,
        "body_ang_vel_w": body_ang_vel_w,
        "root_pos_w": grounded_root_pos.astype(np.float32),
        "root_quat_w": root_quat_wxyz.astype(np.float32),
        "posture_id": np.full((T,), posture_id, dtype=np.int64),
        "target_pelvis_z": grounded_root_pos[:, 2].astype(np.float32),
        "joint_names": np.array(CANONICAL_29DOF_JOINTS, dtype="<U32"),
        "body_names": np.array(body_names, dtype="<U32"),
    }
    stats = {
        "frames": float(T),
        "mean_pelvis_z": float(np.mean(grounded_root_pos[:, 2])),
        "min_head_z": min_head_z,
        "max_head_z": max_head_z,
        "max_ap_thickness": max_ap_thickness,
    }
    return payload, stats


def build_all_motions(lafan_dir: Path | None, out_root: Path, kimodo_dir: Path | None = None) -> None:
    if (out_root / "x2_ultra" / "validation.json").exists():
        raise FileExistsError(
            "Refusing to mix legacy motions into the validated X2 bank. "
            "Pass a fresh --out_dir or rebuild X2 with build_x2_motions.py --out <new-directory>."
        )
    g1_spec = get_embodiment_spec("g1", dof_mode=29)
    x2_spec = get_embodiment_spec("x2", dof_mode=29)

    m_g1, d_g1, _ = build_arena_mjcf("g1", scenario="empty")
    m_x2, d_x2, _ = build_arena_mjcf("x2", scenario="empty")

    g1_out = out_root / "g1"
    x2_out = out_root / "x2_ultra"
    g1_out.mkdir(parents=True, exist_ok=True)
    x2_out.mkdir(parents=True, exist_ok=True)

    raw_g1_clips: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray]] = []

    # 1. Load clean straight LAFAN1 human mocap walk (`upright_walk_00`), while generating smooth zero-skate
    #    embodiment-native turning clips (`upright_walk_01` curved left turn, `upright_walk_02` S-curve turn)
    #    so neither G1 nor X2 suffers from LAFAN1 450-deg spin retargeting skate or leg crossing!
    csv_candidates = []
    if lafan_dir is not None and lafan_dir.is_dir():
        csv_candidates = sorted(lafan_dir.glob("walk*.csv"))[:1]

    if csv_candidates:
        r_pos, r_quat, j29 = load_lafan_g1_csv(csv_candidates[0], start_frame=60, num_frames=210, fps_in=30.0)
        raw_g1_clips.append(("upright_walk_00", POSTURE_UPRIGHT, r_pos, r_quat, j29))
    else:
        r_pos, r_quat, j29 = synthesize_periodic_upright_walk(g1_spec, num_steps=250, vx=0.60)
        raw_g1_clips.append(("upright_walk_00", POSTURE_UPRIGHT, r_pos, r_quat, j29))

    # Optional offline Kimodo-G1 clips (`--kimodo_dir`)
    if kimodo_dir is not None and kimodo_dir.is_dir():
        for kp in sorted(kimodo_dir.glob("*.csv")):
            r_pos, r_quat, j29 = load_lafan_g1_csv(kp, start_frame=0, num_frames=300, fps_in=30.0)
            p_id = POSTURE_CROUCH if "crouch" in kp.stem.lower() else (
                POSTURE_SIDESTEP if "side" in kp.stem.lower() else POSTURE_UPRIGHT
            )
            raw_g1_clips.append((f"kimodo_{kp.stem}", p_id, r_pos, r_quat, j29))

    # 2. Embodiment-native zero-penetration, zero-skate IK clips (turning, crouch & sidestep solved natively on G1 & X2!)
    # Tuple: (name, posture_id, num_steps, vx, vy, wz, crouch_depth, transition_envelope, wz_sin_amp)
    ik_clip_specs = [
        ("upright_walk_01", POSTURE_UPRIGHT, 300, 0.56, 0.0, +0.58, 0.0, False, 0.0),
        ("upright_walk_02", POSTURE_UPRIGHT, 320, 0.56, 0.0, 0.0, 0.0, False, 0.68),
        ("crouch_walk_mid", POSTURE_CROUCH, 300, 0.36, 0.0, 0.0, 0.55, False, 0.0),
        ("crouch_walk_deep", POSTURE_CROUCH, 300, 0.36, 0.0, 0.0, 1.00, False, 0.0),
        ("crouch_transition", POSTURE_CROUCH, 320, 0.38, 0.0, 0.0, 1.00, True, 0.0),
        ("sidestep_left", POSTURE_SIDESTEP, 240, 0.0, +0.30, 0.0, 0.0, False, 0.0),
        ("sidestep_right", POSTURE_SIDESTEP, 240, 0.0, -0.30, 0.0, 0.0, False, 0.0),
    ]

    print(
        f"[CHE DataEngine] Baking 50Hz zero-penetration MuJoCo FK "
        f"({len(raw_g1_clips)} mocap + {len(ik_clip_specs)} embodiment-native IK clips per robot)..."
    )
    for name, posture_id, g1_pos, g1_quat, g1_q29 in raw_g1_clips:
        g1_payload, g1_stats = bake_fk_and_ground_feet_mujoco(
            m_g1, d_g1, g1_spec, g1_pos, g1_quat, g1_q29, posture_id=posture_id, fps=50
        )
        np.savez_compressed(g1_out / f"{name}.npz", **g1_payload)

        x2_q29, x2_pos, x2_quat = retarget_g1_to_x2_canonical(g1_q29, g1_pos, g1_quat)
        x2_payload, x2_stats = bake_fk_and_ground_feet_mujoco(
            m_x2, d_x2, x2_spec, x2_pos, x2_quat, x2_q29, posture_id=posture_id, fps=50
        )
        np.savez_compressed(x2_out / f"{name}.npz", **x2_payload)
        print(
            f"  [OK] {name:<20s} (posture={posture_id}) | "
            f"G1 pelvis_z={g1_stats['mean_pelvis_z']:.3f}m head_max={g1_stats['max_head_z']:.3f}m | "
            f"X2 pelvis_z={x2_stats['mean_pelvis_z']:.3f}m head_max={x2_stats['max_head_z']:.3f}m"
        )

    for name, posture_id, n_steps, vx, vy, wz, c_depth, is_trans, wz_sin in ik_clip_specs:
        g1_pos, g1_quat, g1_q29 = generate_ik_gait_clip(
            m_g1,
            d_g1,
            g1_spec,
            posture_id,
            n_steps,
            vx,
            vy,
            wz,
            crouch_depth=c_depth,
            transition_envelope=is_trans,
            wz_sin_amp=wz_sin,
        )
        g1_payload, g1_stats = bake_fk_and_ground_feet_mujoco(
            m_g1, d_g1, g1_spec, g1_pos, g1_quat, g1_q29, posture_id=posture_id, fps=50
        )
        np.savez_compressed(g1_out / f"{name}.npz", **g1_payload)

        x2_pos, x2_quat, x2_q29 = generate_ik_gait_clip(
            m_x2,
            d_x2,
            x2_spec,
            posture_id,
            n_steps,
            vx,
            vy,
            wz,
            crouch_depth=c_depth,
            transition_envelope=is_trans,
            wz_sin_amp=wz_sin,
        )
        x2_payload, x2_stats = bake_fk_and_ground_feet_mujoco(
            m_x2, d_x2, x2_spec, x2_pos, x2_quat, x2_q29, posture_id=posture_id, fps=50
        )
        np.savez_compressed(x2_out / f"{name}.npz", **x2_payload)
        print(
            f"  [OK] {name:<20s} (posture={posture_id}) | "
            f"G1 pelvis_z={g1_stats['mean_pelvis_z']:.3f}m head_max={g1_stats['max_head_z']:.3f}m | "
            f"X2 pelvis_z={x2_stats['mean_pelvis_z']:.3f}m head_max={x2_stats['max_head_z']:.3f}m"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build G1 & Lingxi X2 multi-posture AMP motion datasets.")
    default_lafan = Path(r"D:\robot\rework\fusion\data_lafan1_raw\g1")
    parser.add_argument("--lafan_dir", type=Path, default=default_lafan if default_lafan.is_dir() else None)
    parser.add_argument("--kimodo_dir", type=Path, default=None, help="Optional folder of Kimodo-G1 generated CSVs.")
    parser.add_argument("--out_dir", type=Path, default=CHE_ROOT / "data" / "motions")
    args = parser.parse_args()
    build_all_motions(args.lafan_dir, args.out_dir, args.kimodo_dir)


if __name__ == "__main__":
    main()
