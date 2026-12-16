"""71-D Pure-Proprioceptive SE(2) World Model, Decoupled Tracker Actor, and Clipped Twin Critic.

Strictly matches the CHE `universal_tracker` observation contract (`10 + 4*D`, where `D` is `29` or `23`)
so exported `policy_jit.pt` / `policy.onnx` drop directly into `run_mujoco_nav.py` and `x2_deploy_bridge.py`.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from che_lab.core.embodiment import EmbodimentSpec
from che_lab.core.obs_builder import get_policy_obs_dim

from .rotations_and_fk import (
    axis_angle_to_quat_wxyz,
    heading_rotmat,
    mat_t_mul,
    mat_t_vec,
    mat_vec,
    quat_conj,
    quat_mul,
    quat_normalize,
    quat_wxyz_to_axis_angle,
    quat_wxyz_to_rotmat,
    rot6d_from_mat,
)

# Pure-proprioceptive state / feature / delta dimensions (always in canonical 29-DoF ordering)
STATE_DIM: int = 71          # p_w(3) + q_wxyz(4) + q_29(29) + v_w(3) + w_w(3) + qd_29(29)
STATE_FEAT_DIM: int = 71     # z(1) + rot6d_h(6) + q_rel_29(29) + v_h(3) + w_b(3) + 0.05*qd_29(29)
DELTA_DIM: int = 70          # dp_h_res(3) + dtheta_b_res(3) + dq_res_29(29) + dv_h(3) + dw_b(3) + dqd_29(29)
CRITIC_REF_FEAT_DIM: int = 36  # ref_root_delta_4d(4) + ref_q_rel_29(29) + ref_vel_h_xy(2) + ref_wz(1)
SUBSTEP_DRIFT_W: float = 0.625  # 4-substep trapezoidal weight (n + 1) / (2n) = 5/8

_CUDA_BF16_SUPPORTED: bool = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())


def _autocast_ctx(x: Tensor):
    if x.is_cuda and _CUDA_BF16_SUPPORTED:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


# ---------------------------------------------------------------------------
# 71-D state packing, SE(2)-invariant features, and 0.625 trapezoidal integration
# ---------------------------------------------------------------------------


def unpack_state_71d(s: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Unpack 71-D state into `(p_w, q_wxyz, q_29, v_w, w_w, qd_29)`."""
    p_w = s[..., 0:3]
    q_wxyz = quat_normalize(s[..., 3:7])
    q_29 = s[..., 7:36]
    v_w = s[..., 36:39]
    w_w = s[..., 39:42]
    qd_29 = s[..., 42:71]
    return p_w, q_wxyz, q_29, v_w, w_w, qd_29


def pack_state_71d(
    p_w: Tensor,
    q_wxyz: Tensor,
    q_29: Tensor,
    v_w: Tensor,
    w_w: Tensor,
    qd_29: Tensor,
) -> Tensor:
    """Pack canonical 71-D pure-proprioceptive state."""
    return torch.cat((p_w, quat_normalize(q_wxyz), q_29, v_w, w_w, qd_29), dim=-1)


def extract_se2_state_features(s_t: Tensor, q0_29: Tensor) -> Tensor:
    """Extract strictly SE(2)-invariant 71-D world-model features `phi(s_t)`.

    Layout: `[root_z(1), rot6d(H^T R)(6), q_29 - q0_29(29), H^T v_w(3), R^T w_w(3), 0.05 * qd_29(29)]`.
    """
    p_w, q_wxyz, q_29, v_w, w_w, qd_29 = unpack_state_71d(s_t)
    R_t = quat_wxyz_to_rotmat(q_wxyz)
    H_t = heading_rotmat(R_t)

    root_z = p_w[..., 2:3]
    root_rot6d_h = rot6d_from_mat(mat_t_mul(H_t, R_t))
    q_rel_29 = q_29 - q0_29
    lin_vel_h = mat_t_vec(H_t, v_w)
    ang_vel_b = mat_t_vec(R_t, w_w)
    qd_scaled_29 = 0.05 * qd_29
    return torch.cat((root_z, root_rot6d_h, q_rel_29, lin_vel_h, ang_vel_b, qd_scaled_29), dim=-1)


def integrate_state(
    s_t: Tensor,
    delta_t: Tensor,
    dt: float = 0.02,
    drift_w: float = SUBSTEP_DRIFT_W,
) -> Tensor:
    """4-substep semi-implicit trapezoidal integration (`0.375 * v_t + 0.625 * v_{t+1}`) from `s_t` + `delta_t`."""
    p_w, q_wxyz, q_29, v_w, w_w, qd_29 = unpack_state_71d(s_t)
    R_t = quat_wxyz_to_rotmat(q_wxyz)
    H_t = heading_rotmat(R_t)

    dp_h_res = delta_t[..., 0:3]
    dtheta_b_res = delta_t[..., 3:6]
    dq_res = delta_t[..., 6:35]
    dv_h = delta_t[..., 35:38]
    dw_b = delta_t[..., 38:41]
    dqd = delta_t[..., 41:70]

    # Velocity updates
    v_next = v_w + mat_vec(H_t, dv_h)
    w_next = w_w + mat_vec(R_t, dw_b)
    qd_next = qd_29 + dqd

    # Weighted trapezoidal drift velocities
    w0 = 1.0 - drift_w
    v_drift = w0 * v_w + drift_w * v_next
    w_drift = w0 * w_w + drift_w * w_next
    w_drift_b = mat_t_vec(R_t, w_drift)
    qd_drift = w0 * qd_29 + drift_w * qd_next

    # Pose & joint updates: R_{t+1} = R_t * exp((R_t^T w_drift * dt + dtheta_b_res)^)
    p_next = p_w + v_drift * dt + mat_vec(H_t, dp_h_res)
    dq_rot = axis_angle_to_quat_wxyz(w_drift_b * dt + dtheta_b_res)
    q_next_quat = quat_normalize(quat_mul(q_wxyz, dq_rot))
    # Canonicalize hemisphere (w >= 0) so state space stays single-sheeted
    sign = torch.where(q_next_quat[..., :1] < 0.0, -torch.ones_like(q_next_quat[..., :1]), torch.ones_like(q_next_quat[..., :1]))
    q_next_quat = q_next_quat * sign
    q_next = q_29 + qd_drift * dt + dq_res

    return pack_state_71d(p_next, q_next_quat, q_next, v_next, w_next, qd_next)


def compute_target_delta(
    s_t: Tensor,
    s_next: Tensor,
    dt: float = 0.02,
    drift_w: float = SUBSTEP_DRIFT_W,
) -> Tensor:
    """Exact inverse of `integrate_state`: maps `(s_t, s_{t+1}) -> delta_t (..., 70)`."""
    p0, q0, j0, v0, w0_vec, jd0 = unpack_state_71d(s_t)
    p1, q1, j1, v1, w1_vec, jd1 = unpack_state_71d(s_next)

    R_t = quat_wxyz_to_rotmat(q0)
    H_t = heading_rotmat(R_t)

    dv_h = mat_t_vec(H_t, v1 - v0)
    dw_b = mat_t_vec(R_t, w1_vec - w0_vec)
    dqd = jd1 - jd0

    c0 = 1.0 - drift_w
    v_drift = c0 * v0 + drift_w * v1
    w_drift_b = mat_t_vec(R_t, c0 * w0_vec + drift_w * w1_vec)
    jd_drift = c0 * jd0 + drift_w * jd1

    dp_h_res = mat_t_vec(H_t, p1 - p0 - v_drift * dt)
    dtheta_b_res = quat_wxyz_to_axis_angle(quat_mul(quat_conj(q0), q1)) - w_drift_b * dt
    dq_res = j1 - j0 - jd_drift * dt

    return torch.cat((dp_h_res, dtheta_b_res, dq_res, dv_h, dw_b, dqd), dim=-1)


def compute_local_state_error(s_pred: Tensor, s_true: Tensor) -> Tensor:
    """Compute 70-D SE(2)/SO(3)-invariant local-frame error `e(s_pred, s_true)`."""
    p_hat, q_hat, j_hat, v_hat, w_hat, jd_hat = unpack_state_71d(s_pred)
    p_tru, q_tru, j_tru, v_tru, w_tru, jd_tru = unpack_state_71d(s_true)

    R_tru = quat_wxyz_to_rotmat(q_tru)
    H_tru = heading_rotmat(R_tru)

    ep_h = mat_t_vec(H_tru, p_hat - p_tru)
    etheta_b = quat_wxyz_to_axis_angle(quat_mul(quat_conj(q_tru), q_hat))
    ej = j_hat - j_tru
    ev_h = mat_t_vec(H_tru, v_hat - v_tru)
    ew_b = mat_t_vec(R_tru, w_hat - w_tru)
    ejd = jd_hat - jd_tru

    return torch.cat((ep_h, etheta_b, ej, ev_h, ew_b, ejd), dim=-1)


# ---------------------------------------------------------------------------
# Normalizer & neural network building blocks
# ---------------------------------------------------------------------------


class RunningMeanStd(nn.Module):
    """Differentiable running mean/variance normalizer (TorchScript & ONNX friendly)."""

    def __init__(self, shape: int | Sequence[int], eps: float = 1e-5, clip: float = 10.0) -> None:
        super().__init__()
        if isinstance(shape, int):
            shape = (shape,)
        self.eps: float = float(eps)
        self.clip: float = float(clip)
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float64))

    @torch.jit.unused
    @torch.no_grad()
    def update(self, x: Tensor) -> None:
        flat = x.detach().reshape(-1, self.mean.shape[-1]).float()
        if flat.shape[0] < 2:
            return
        finite_rows = torch.isfinite(flat).all(dim=-1)
        if not bool(finite_rows.all()):
            flat = flat[finite_rows]
            if flat.shape[0] < 2:
                return
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)
        batch_count = float(flat.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * (batch_count / tot_count.float())
        m_a = self.var * self.count.float()
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta * delta) * (self.count.float() * batch_count / tot_count.float())
        new_var = (m2 / tot_count.float()).clamp_min(1e-6)

        self.mean.copy_(new_mean)
        self.var.copy_(new_var)
        self.count.copy_(tot_count)

    def forward(self, x: Tensor) -> Tensor:
        std = torch.sqrt(self.var + self.eps)
        return ((x - self.mean) / std).clamp(-self.clip, self.clip)


def _build_ln_silu_mlp(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int | None = None,
    out_gain: float = 1.0,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        lin = nn.Linear(prev, h)
        nn.init.orthogonal_(lin.weight, gain=1.414)
        nn.init.zeros_(lin.bias)
        layers.extend([lin, nn.LayerNorm(h), nn.SiLU()])
        prev = h
    if out_dim is not None:
        head = nn.Linear(prev, out_dim)
        nn.init.orthogonal_(head.weight, gain=out_gain)
        nn.init.zeros_(head.bias)
        layers.append(head)
    return nn.Sequential(*layers)


def build_residual_mask(active_joint_names: Sequence[str], legs_use_residual: bool = False) -> Tensor:
    """Build `(D,)` mask: 12 leg joints (`hip_/knee_/ankle_`) = `0.0`, waist/arm joints = `1.0`."""
    if legs_use_residual:
        return torch.ones(len(active_joint_names), dtype=torch.float32)
    mask = [
        0.0 if any(tok in name for tok in ("hip_", "knee_", "ankle_")) else 1.0
        for name in active_joint_names
    ]
    return torch.tensor(mask, dtype=torch.float32)


# ---------------------------------------------------------------------------
# 1. Pure-proprioceptive SE(2) world model
# ---------------------------------------------------------------------------


class ProprioWorldModel(nn.Module):
    """Differentiable 71-D SE(2)-invariant pure-proprioceptive world model (3x1024 LN+SiLU, zero-init head)."""

    def __init__(
        self,
        spec: EmbodimentSpec,
        hidden_dims: Sequence[int] = (1024, 1024, 1024),
        dt: float = 0.02,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.dof_mode: int = spec.dof_mode
        self.dt: float = float(dt)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)

        self.register_buffer("q0_29", torch.tensor(spec.default_joint_pos_29, dtype=torch.float32))
        self.register_buffer("action_scale_29", torch.tensor(spec.action_scale_29, dtype=torch.float32))
        self.register_buffer("joint_lower_29", torch.tensor(spec.joint_lower_29, dtype=torch.float32))
        self.register_buffer("joint_upper_29", torch.tensor(spec.joint_upper_29, dtype=torch.float32))
        self.register_buffer("active_indices_in_29", torch.tensor(spec.active_indices_in_29, dtype=torch.long))

        self.obs_rms = RunningMeanStd(STATE_FEAT_DIM)
        self.delta_rms = RunningMeanStd(DELTA_DIM, eps=1e-8)
        self.nom_rms = RunningMeanStd(DELTA_DIM, eps=1e-8)

        # Input: phi(s_t) [71] + action_29_norm [29] = 100
        self.trunk = _build_ln_silu_mlp(STATE_FEAT_DIM + 29, self.hidden_dims, out_dim=None)
        self.delta_head = nn.Linear(self.hidden_dims[-1], DELTA_DIM)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def delta_std(self) -> Tensor:
        return torch.sqrt(self.delta_rms.var + 1e-8).clamp_min(1e-4)

    def nom_std(self) -> Tensor:
        return torch.sqrt(self.nom_rms.var + 1e-8).clamp_min(1e-3)

    def action_to_29_norm(self, raw_action: Tensor) -> Tensor:
        """Map `(..., D)` active action into canonical 29-D normalized setpoint `(q_target_29 - q0_29) / scale_29`.

        When `D == 23`, frozen wrist joints stay at `q0_29`, giving exactly `0.0` normalized offset.
        """
        if raw_action.shape[-1] == 29:
            a_29 = raw_action
        else:
            a_29 = raw_action.new_zeros(*raw_action.shape[:-1], 29)
            a_29 = a_29.index_copy(-1, self.active_indices_in_29, raw_action)
        q_target_29 = (self.q0_29 + self.action_scale_29 * a_29).clamp(self.joint_lower_29, self.joint_upper_29)
        return (q_target_29 - self.q0_29) / self.action_scale_29.clamp_min(1e-6)

    @torch.no_grad()
    def update_normalizers(self, s_t: Tensor, s_next: Tensor, dt: float | None = None) -> None:
        step_dt = self.dt if dt is None else float(dt)
        if s_t.shape[0] < 2:
            return
        phi = extract_se2_state_features(s_t, self.q0_29)
        target_delta = compute_target_delta(s_t, s_next, dt=step_dt)
        nom_err = compute_local_state_error(s_next, s_t)
        self.obs_rms.update(phi)
        self.delta_rms.update(target_delta)
        self.nom_rms.update(nom_err)

    def predict_delta(self, s_t: Tensor, raw_action: Tensor) -> Tensor:
        """Predict 70-D local integration residual `delta_t` from `(s_t, raw_action)`."""
        phi = extract_se2_state_features(s_t, self.q0_29)
        phi_n = self.obs_rms(phi)
        act_29_norm = self.action_to_29_norm(raw_action).clamp(-10.0, 10.0)
        x = torch.cat((phi_n, act_29_norm), dim=-1)
        with _autocast_ctx(x):
            h = self.trunk(x)
        raw_delta = self.delta_head(h.float())
        return raw_delta * self.delta_std()

    def step(self, s_t: Tensor, raw_action: Tensor, dt: float | None = None) -> Tensor:
        """Predict next 71-D state `s_{t+1}` via 0.625 semi-implicit trapezoidal integration."""
        step_dt = self.dt if dt is None else float(dt)
        delta_t = self.predict_delta(s_t, raw_action)
        return integrate_state(s_t, delta_t, dt=step_dt)

    def forward(self, s_t: Tensor, raw_action: Tensor, dt: float | None = None) -> Tensor:
        return self.step(s_t, raw_action, dt=dt)


# ---------------------------------------------------------------------------
# 2. Universal Tracker Actor (10 + 4*D -> D, TorchScript & ONNX self-contained)
# ---------------------------------------------------------------------------


class SuperMimicTrackerPolicy(nn.Module):
    """Self-contained 50Hz Universal Tracker Actor (`obs: 10+4*D -> raw_action: D`).

    Includes built-in differentiable `obs_rms` and upper/lower-body decoupled reference feedforward:
        mu(obs) = MLP_ELU(obs_rms(obs)) + residual_mask * (q_ref_rel / active_action_scale)
    where `q_ref_rel = obs[..., 10 : 10 + D]`, legs have `residual_mask == 0.0`, and waist/arms have `1.0`.
    """

    def __init__(
        self,
        spec: EmbodimentSpec,
        hidden_dims: Sequence[int] = (512, 256, 128),
        use_ref_residual: bool = True,
        legs_use_residual: bool = False,
    ) -> None:
        super().__init__()
        self.robot_name: str = spec.robot_name
        self.dof_mode: int = spec.dof_mode
        self.obs_dim: int = get_policy_obs_dim(spec, "universal_tracker")
        self.action_dim: int = spec.num_actions
        self.hidden_dims: tuple[int, ...] = tuple(int(h) for h in hidden_dims)
        self.use_ref_residual: bool = bool(use_ref_residual)
        self.legs_use_residual: bool = bool(legs_use_residual)

        self.obs_rms = RunningMeanStd(self.obs_dim)

        layers: list[nn.Module] = []
        prev = self.obs_dim
        for h in self.hidden_dims:
            lin = nn.Linear(prev, h)
            nn.init.orthogonal_(lin.weight, gain=1.414)
            nn.init.zeros_(lin.bias)
            layers.extend([lin, nn.ELU()])
            prev = h
        out_head = nn.Linear(prev, self.action_dim)
        nn.init.orthogonal_(out_head.weight, gain=0.01)
        nn.init.zeros_(out_head.bias)
        layers.append(out_head)
        self.mlp = nn.Sequential(*layers)

        self.register_buffer(
            "residual_mask",
            build_residual_mask(spec.active_joint_names, legs_use_residual=legs_use_residual),
        )
        self.register_buffer(
            "active_action_scale",
            torch.tensor(spec.active_action_scale, dtype=torch.float32).clamp_min(1e-6),
        )

    @torch.jit.unused
    @torch.no_grad()
    def update_obs_rms(self, obs: Tensor) -> None:
        self.obs_rms.update(obs)

    def forward(self, obs: Tensor) -> Tensor:
        """Deterministic single-input `obs` -> single-output `actions` (TorchScript & ONNX compatible)."""
        obs_n = self.obs_rms(obs)
        net_out = self.mlp(obs_n)
        if self.use_ref_residual:
            q_ref_rel = obs[..., 10 : 10 + self.action_dim]
            ref_ff = (q_ref_rel / self.active_action_scale) * self.residual_mask
            return net_out + ref_ff
        return net_out


# ---------------------------------------------------------------------------
# 3. Clipped Twin Critic (`[0, V_max]` hard value bound for 32-step BPTT safety)
# ---------------------------------------------------------------------------


class TwinSuperMimicCritic(nn.Module):
    """Dual-head value network with reachable value-range clamping `[0, V_max]`."""

    def __init__(
        self,
        state_feat_dim: int = STATE_FEAT_DIM,
        ref_feat_dim: int = CRITIC_REF_FEAT_DIM,
        hidden_dims: Sequence[int] = (512, 256, 128),
        v_max: float = 9.0,
    ) -> None:
        super().__init__()
        self.in_dim: int = int(state_feat_dim) + int(ref_feat_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.v_max: float = float(v_max)

        self.in_rms = RunningMeanStd(self.in_dim)
        self.head1 = _build_ln_silu_mlp(self.in_dim, self.hidden_dims, out_dim=1, out_gain=1.0)
        self.head2 = _build_ln_silu_mlp(self.in_dim, self.hidden_dims, out_dim=1, out_gain=1.0)

    @torch.no_grad()
    def update_rms(self, x: Tensor) -> None:
        self.in_rms.update(x)

    def forward_raw(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return unclamped `(v1, v2)` of shape `(...,)` for regression training without saturation."""
        x_n = self.in_rms(x)
        with _autocast_ctx(x_n):
            v1 = self.head1(x_n).squeeze(-1)
            v2 = self.head2(x_n).squeeze(-1)
        return v1.float(), v2.float()

    def forward_all(self, x: Tensor) -> Tensor:
        """Return clamped head predictions `(2, ...)` strictly inside `[0.0, v_max]`."""
        v1, v2 = self.forward_raw(x)
        return torch.stack((v1, v2), dim=0).clamp(0.0, self.v_max)

    def forward(self, x: Tensor, pessimistic: bool = False) -> Tensor:
        """Return clamped scalar value `(...)` strictly inside `[0.0, v_max]` (mean or pessimistic min)."""
        both = self.forward_all(x)
        if pessimistic:
            return both.min(dim=0).values
        return both.mean(dim=0)
