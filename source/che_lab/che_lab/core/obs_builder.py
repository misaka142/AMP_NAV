"""Unified Sim-to-Sim & Sim-to-Real Isomorphic Observation Builders (PyTorch & NumPy).

Guarantees bit-exact observation vector layout across:
1. Server `IsaacLab v2.3.0` massive parallel RL training (`che_lab.tasks`),
2. Local Windows `MuJoCo` 500Hz Sim-to-Sim closed-loop evaluation (`scripts/sim2sim/run_mujoco_nav.py`),
3. Real AgiBot Lingxi X2 / Unitree G1 onboard ONNX runtime (`deploy/agibot_x2/`).

All joint vectors use `EmbodimentSpec.active_joint_names` order (`D = 29` or `D = 23`).
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import torch

from .embodiment import EmbodimentSpec
from .perception import DEFAULT_RAY_CFG

TaskObsMode = Literal["vel_3d", "posture_5d", "perceptive_nav", "universal_tracker"]


def get_policy_obs_dim(spec: EmbodimentSpec, mode: TaskObsMode, *, height_error: bool = False,
                       heading_error: bool = False) -> int:
    """Return exact policy observation dimension for a given embodiment & task mode."""
    D = spec.num_actions
    if mode == "vel_3d":
        return 9 + 3 * D
    if mode == "posture_5d":
        return 14 + 3 * D + int(height_error) + 2 * int(heading_error)
    if mode == "perceptive_nav":
        return 10 + 3 * D + DEFAULT_RAY_CFG.num_rays
    if mode == "universal_tracker":
        return 10 + 4 * D
    raise ValueError(f"Unknown TaskObsMode: {mode}")


def quat_rotate_inverse_torch(q_wxyz: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector `v` `(..., 3)` by the inverse of unit quaternion `q_wxyz` `(..., 4)`."""
    q_w = q_wxyz[..., 0:1]
    q_vec = q_wxyz[..., 1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * (torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0)
    return a - b + c


def quat_rotate_inverse_np(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """NumPy version of `quat_rotate_inverse_torch` for single or batched vectors."""
    q_w = q_wxyz[..., 0:1]
    q_vec = q_wxyz[..., 1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = np.cross(q_vec, v) * q_w * 2.0
    c = q_vec * (np.sum(q_vec * v, axis=-1, keepdims=True) * 2.0)
    return (a - b + c).astype(np.float32)


def projected_gravity_from_quat_np(q_wxyz: np.ndarray) -> np.ndarray:
    g_w = np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), q_wxyz.shape[:-1] + (3,))
    return quat_rotate_inverse_np(q_wxyz, g_w)


def build_obs_vel_3d_np(
    spec: EmbodimentSpec,
    base_ang_vel_b: np.ndarray,
    projected_gravity_b: np.ndarray,
    cmd_3d: np.ndarray,
    joint_pos_active: np.ndarray,
    joint_vel_active: np.ndarray,
    last_action: np.ndarray,
) -> np.ndarray:
    """Phase 1 (Criterion 1): `9 + 3*D` upright velocity tracking observation."""
    q_rel = joint_pos_active - spec.default_active_pos
    return np.concatenate(
        [
            base_ang_vel_b * 0.25,
            projected_gravity_b,
            cmd_3d[:3],
            q_rel,
            joint_vel_active * 0.05,
            last_action,
        ],
        axis=-1,
    ).astype(np.float32)


def build_obs_posture_5d_np(
    spec: EmbodimentSpec,
    base_ang_vel_b: np.ndarray,
    projected_gravity_b: np.ndarray,
    pelvis_z: float,
    cmd_5d: np.ndarray,
    joint_pos_active: np.ndarray,
    joint_vel_active: np.ndarray,
    last_action: np.ndarray,
    *,
    height_error: bool = False,
    heading_error: float | None = None,
) -> np.ndarray:
    """v1 appends height error in 10 cm units. v2 adds actual minus desired yaw (rad)."""
    q_rel = joint_pos_active - spec.default_active_pos
    posture_id = int(round(float(cmd_5d[4])))
    onehot = np.zeros(3, dtype=np.float32)
    onehot[max(0, min(2, posture_id))] = 1.0
    obs = np.concatenate(
        [
            base_ang_vel_b * 0.25,
            projected_gravity_b,
            np.array([pelvis_z], dtype=np.float32),
            cmd_5d[:3],
            np.array([cmd_5d[3]], dtype=np.float32),
            onehot,
            q_rel,
            joint_vel_active * 0.05,
            last_action,
        ],
        axis=-1,
    ).astype(np.float32)
    if height_error:
        error = np.clip((pelvis_z - cmd_5d[3]) / .10, -3., 3.)
        obs = np.concatenate([obs, np.array([error], dtype=np.float32)])
    if heading_error is not None:
        delta = np.array([math.sin(heading_error), math.cos(heading_error) - 1.], dtype=np.float32)
        obs = np.concatenate([obs, delta])
    return obs


def build_obs_perceptive_nav_np(
    spec: EmbodimentSpec,
    pelvis_pos_w: np.ndarray,
    pelvis_quat_wxyz: np.ndarray,
    base_ang_vel_b: np.ndarray,
    goal_xy_w: np.ndarray | tuple[float, float],
    joint_pos_active: np.ndarray,
    joint_vel_active: np.ndarray,
    last_action: np.ndarray,
    rays_3d_norm: np.ndarray,
) -> np.ndarray:
    """Phase 2B (Criterion 2 End-to-End Single Policy): `115 + 3*D` perceptive navigation observation."""
    proj_g = projected_gravity_from_quat_np(pelvis_quat_wxyz)
    dx = float(goal_xy_w[0]) - float(pelvis_pos_w[0])
    dy = float(goal_xy_w[1]) - float(pelvis_pos_w[1])
    dist = math.hypot(dx, dy)
    w, x, y, z = [float(v) for v in pelvis_quat_wxyz]
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    heading_err = math.atan2(dy, dx) - yaw
    goal_polar = np.array(
        [min(dist, 6.0) / 6.0, math.cos(heading_err), math.sin(heading_err)],
        dtype=np.float32,
    )
    q_rel = joint_pos_active - spec.default_active_pos
    return np.concatenate(
        [
            base_ang_vel_b * 0.25,
            proj_g,
            np.array([float(pelvis_pos_w[2])], dtype=np.float32),
            goal_polar,
            q_rel,
            joint_vel_active * 0.05,
            last_action,
            rays_3d_norm,
        ],
        axis=-1,
    ).astype(np.float32)


def build_obs_universal_tracker_np(
    spec: EmbodimentSpec,
    base_ang_vel_b: np.ndarray,
    projected_gravity_b: np.ndarray,
    ref_root_delta_4d: np.ndarray,
    ref_joint_pos_active: np.ndarray,
    joint_pos_active: np.ndarray,
    joint_vel_active: np.ndarray,
    last_action: np.ndarray,
) -> np.ndarray:
    """Phase 3 (50Hz Universal Tracker): `10 + 4*D` reference-tracking observation."""
    q_ref_rel = ref_joint_pos_active - spec.default_active_pos
    q_rel = joint_pos_active - spec.default_active_pos
    return np.concatenate(
        [
            base_ang_vel_b * 0.25,
            projected_gravity_b,
            ref_root_delta_4d,
            q_ref_rel,
            q_rel,
            joint_vel_active * 0.05,
            last_action,
        ],
        axis=-1,
    ).astype(np.float32)


def build_obs_torch(
    spec: EmbodimentSpec,
    mode: TaskObsMode,
    base_ang_vel_b: torch.Tensor,
    projected_gravity_b: torch.Tensor,
    joint_pos_active: torch.Tensor,
    joint_vel_active: torch.Tensor,
    last_action: torch.Tensor,
    pelvis_z: torch.Tensor | None = None,
    cmd: torch.Tensor | None = None,
    goal_polar_b: torch.Tensor | None = None,
    rays_3d_norm: torch.Tensor | None = None,
    ref_root_delta_4d: torch.Tensor | None = None,
    ref_joint_pos_active: torch.Tensor | None = None,
    default_active_pos: torch.Tensor | None = None,
    *,
    height_error: bool = False,
    heading_error: torch.Tensor | None = None,
) -> torch.Tensor:
    """Batched GPU PyTorch observation builder matching `build_obs_*_np` to `< 1e-6`."""
    device = joint_pos_active.device
    if default_active_pos is not None:
        q0 = default_active_pos.to(dtype=joint_pos_active.dtype).unsqueeze(0)
    else:
        q0 = torch.tensor(spec.default_active_pos, dtype=joint_pos_active.dtype, device=device).unsqueeze(0)
    q_rel = joint_pos_active - q0

    if mode == "vel_3d":
        assert cmd is not None
        return torch.cat(
            [base_ang_vel_b * 0.25, projected_gravity_b, cmd[:, :3], q_rel, joint_vel_active * 0.05, last_action],
            dim=-1,
        )

    if mode == "posture_5d":
        assert pelvis_z is not None and cmd is not None
        pids = cmd[:, 4].round().to(torch.long).clamp(0, 2)
        onehot = torch.nn.functional.one_hot(pids, num_classes=3).to(joint_pos_active.dtype)
        obs = torch.cat(
            [
                base_ang_vel_b * 0.25,
                projected_gravity_b,
                pelvis_z.reshape(-1, 1),
                cmd[:, :3],
                cmd[:, 3:4],
                onehot,
                q_rel,
                joint_vel_active * 0.05,
                last_action,
            ],
            dim=-1,
        )
        if height_error:
            error = ((pelvis_z.reshape(-1) - cmd[:, 3]) / .10).clamp(-3., 3.)
            obs = torch.cat([obs, error[:, None]], dim=-1)
        if heading_error is not None:
            delta = torch.stack([heading_error.sin(), heading_error.cos() - 1.], dim=-1)
            obs = torch.cat([obs, delta], dim=-1)
        return obs

    if mode == "perceptive_nav":
        assert pelvis_z is not None and goal_polar_b is not None and rays_3d_norm is not None
        return torch.cat(
            [
                base_ang_vel_b * 0.25,
                projected_gravity_b,
                pelvis_z.reshape(-1, 1),
                goal_polar_b,
                q_rel,
                joint_vel_active * 0.05,
                last_action,
                rays_3d_norm,
            ],
            dim=-1,
        )

    if mode == "universal_tracker":
        assert ref_root_delta_4d is not None and ref_joint_pos_active is not None
        q_ref_rel = ref_joint_pos_active - q0
        return torch.cat(
            [
                base_ang_vel_b * 0.25,
                projected_gravity_b,
                ref_root_delta_4d,
                q_ref_rel,
                q_rel,
                joint_vel_active * 0.05,
                last_action,
            ],
            dim=-1,
        )

    raise ValueError(f"Unknown TaskObsMode: {mode}")
