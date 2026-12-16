"""Multi-Posture Motion Bank, GPU Sequence Replay Buffer, Differentiable Tracker Rewards & 32-Step BPTT Trainer.

Zero IsaacLab dependency: runs standalone on local Windows CUDA/CPU for unit verification,
and plugs cleanly into IsaacLab parallel environments via `scripts/train_supermimic_tracker.py`.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, NamedTuple, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from che_lab.core.embodiment import CANONICAL_29DOF_JOINTS, CHE_ROOT, EmbodimentSpec, get_embodiment_spec
from che_lab.core.obs_builder import build_obs_torch

from .rotations_and_fk import (
    DifferentiableMjTreeKinematics,
    heading_rotmat,
    mat_t_vec,
    quat_wxyz_to_rotmat,
)
from .wm_and_networks import (
    CRITIC_REF_FEAT_DIM,
    ProprioWorldModel,
    STATE_DIM,
    SuperMimicTrackerPolicy,
    TwinSuperMimicCritic,
    compute_local_state_error,
    extract_se2_state_features,
    pack_state_71d,
    unpack_state_71d,
)

# Theoretical maximum per-step reward: dt * (1.2 + 1.2 + 0.8 + 0.8 + 0.5) = 0.02 * 4.5 = 0.09
MAX_STEP_REWARD_RATE: float = 4.5
MAX_STEP_REWARD: float = 0.02 * MAX_STEP_REWARD_RATE


# ---------------------------------------------------------------------------
# Reference data structures & Multi-Posture GPU Motion Bank
# ---------------------------------------------------------------------------


class RefTrackerBatch(NamedTuple):
    """Batched reference frame targets queried from `MultiPostureMotionBank`."""

    joint_pos_29: Tensor       # (..., 29)
    joint_pos_active: Tensor   # (..., D)
    joint_vel_29: Tensor       # (..., 29)
    root_pos_w: Tensor         # (..., 3)
    root_quat_w: Tensor        # (..., 4)
    root_z: Tensor             # (...,)
    vel_h_xy: Tensor           # (..., 2) horizontal linear velocity in ref heading frame
    ang_vel_z: Tensor          # (...,) world yaw rate
    key_pos_h: Tensor          # (..., K, 3) tracked body offsets in ref heading frame
    ref_root_delta_4d: Tensor  # (..., 4) [dx_b, dy_b, target_pelvis_z, dyaw_b]
    critic_ref_feat: Tensor    # (..., 36) [ref_root_delta_4d(4), q_ref_rel_29(29), vel_h_xy(2), ang_vel_z(1)]
    posture_id: Tensor         # (...,) long


class MultiPostureMotionBank:
    """GPU-resident 50Hz multi-posture reference motion bank with posture-balanced RSI sampling."""

    def __init__(
        self,
        fk: DifferentiableMjTreeKinematics,
        motions_dir: str | Path | None = None,
        motion_files: Sequence[str | Path] | None = None,
        dt: float = 0.02,
        device: str | torch.device | None = None,
    ) -> None:
        self.fk = fk
        self.spec: EmbodimentSpec = fk.spec
        self.dt: float = float(dt)
        self.device = torch.device(device) if device is not None else fk.default_joint_pos_29.device

        if motion_files is not None:
            paths = [Path(p) for p in motion_files]
        else:
            if motions_dir is None:
                folder = "g1" if self.spec.robot_name == "g1" else "x2_ultra"
                motions_dir = CHE_ROOT / "data" / "motions" / folder
            paths = sorted(Path(motions_dir).glob("*.npz"))

        if not paths:
            raise FileNotFoundError(f"No .npz motion files found for robot '{self.spec.robot_name}'.")

        self.clip_names: list[str] = []
        clip_starts: list[int] = []
        clip_lengths: list[int] = []
        clip_postures: list[int] = []

        root_pos_list: list[Tensor] = []
        root_quat_list: list[Tensor] = []
        root_lin_vel_list: list[Tensor] = []
        root_ang_vel_list: list[Tensor] = []
        joint_pos_list: list[Tensor] = []
        joint_vel_list: list[Tensor] = []
        posture_list: list[Tensor] = []
        key_pos_h_list: list[Tensor] = []
        vel_h_xy_list: list[Tensor] = []
        ang_vel_z_list: list[Tensor] = []
        ref_r4_list: list[Tensor] = []

        cursor = 0
        fk_dev = self.fk.default_joint_pos_29.device
        for p in paths:
            data = np.load(p, allow_pickle=False)
            r_pos = np.asarray(data["root_pos_w"], dtype=np.float32)
            r_quat = np.asarray(data["root_quat_w"], dtype=np.float32)
            # Canonicalize hemisphere w >= 0
            r_quat = np.where(r_quat[:, :1] < 0.0, -r_quat, r_quat)
            r_quat = r_quat / np.maximum(np.linalg.norm(r_quat, axis=-1, keepdims=True), 1e-8)

            j_pos = np.asarray(data["joint_pos"], dtype=np.float32)
            if "joint_vel" in data:
                j_vel = np.asarray(data["joint_vel"], dtype=np.float32)
            else:
                j_vel = np.gradient(j_pos, self.dt, axis=0).astype(np.float32)

            T = int(j_pos.shape[0])
            if "body_lin_vel_w" in data and "body_ang_vel_w" in data and "body_names" in data:
                b_names = [str(n) for n in data["body_names"].tolist()]
                pelvis_idx = b_names.index(self.spec.pelvis_body_name) if self.spec.pelvis_body_name in b_names else 0
                r_lv = np.asarray(data["body_lin_vel_w"][:, pelvis_idx], dtype=np.float32)
                r_av = np.asarray(data["body_ang_vel_w"][:, pelvis_idx], dtype=np.float32)
            else:
                r_lv = np.gradient(r_pos, self.dt, axis=0).astype(np.float32)
                r_av = np.zeros((T, 3), dtype=np.float32)

            if "posture_id" in data:
                p_arr = np.asarray(data["posture_id"], dtype=np.int64).reshape(-1)
                if p_arr.shape[0] == 1:
                    p_arr = np.full((T,), int(p_arr[0]), dtype=np.int64)
            else:
                p_arr = np.zeros((T,), dtype=np.int64)

            t_rpos = torch.tensor(r_pos, dtype=torch.float32, device=fk_dev)
            t_rquat = torch.tensor(r_quat, dtype=torch.float32, device=fk_dev)
            t_rlv = torch.tensor(r_lv, dtype=torch.float32, device=fk_dev)
            t_rav = torch.tensor(r_av, dtype=torch.float32, device=fk_dev)
            t_jpos = torch.tensor(j_pos, dtype=torch.float32, device=fk_dev)
            t_jvel = torch.tensor(j_vel, dtype=torch.float32, device=fk_dev)

            with torch.no_grad():
                R_ref = quat_wxyz_to_rotmat(t_rquat)
                H_ref = heading_rotmat(R_ref)
                fk_out = self.fk(t_rpos, R_ref, t_jpos)
                key_h = mat_t_vec(H_ref.unsqueeze(-3), fk_out.body_pos_w - t_rpos.unsqueeze(-2))
                v_h = mat_t_vec(H_ref, t_rlv)
                wz = t_rav[:, 2]
                ref_r4 = torch.stack((v_h[:, 0] * self.dt, v_h[:, 1] * self.dt, t_rpos[:, 2], wz * self.dt), dim=-1)

            self.clip_names.append(p.stem)
            clip_starts.append(cursor)
            clip_lengths.append(T)
            clip_postures.append(int(p_arr[0]))
            cursor += T

            root_pos_list.append(t_rpos.to(self.device))
            root_quat_list.append(t_rquat.to(self.device))
            root_lin_vel_list.append(t_rlv.to(self.device))
            root_ang_vel_list.append(t_rav.to(self.device))
            joint_pos_list.append(t_jpos.to(self.device))
            joint_vel_list.append(t_jvel.to(self.device))
            posture_list.append(torch.tensor(p_arr, dtype=torch.long, device=self.device))
            key_pos_h_list.append(key_h.to(self.device))
            vel_h_xy_list.append(v_h[:, :2].to(self.device))
            ang_vel_z_list.append(wz.to(self.device))
            ref_r4_list.append(ref_r4.to(self.device))

        self.num_clips: int = len(self.clip_names)
        self.total_frames: int = cursor
        self.clip_starts = torch.tensor(clip_starts, dtype=torch.long, device=self.device)
        self.clip_lengths = torch.tensor(clip_lengths, dtype=torch.long, device=self.device)
        self.clip_postures = torch.tensor(clip_postures, dtype=torch.long, device=self.device)

        self.root_pos_w = torch.cat(root_pos_list, dim=0)
        self.root_quat_w = torch.cat(root_quat_list, dim=0)
        self.root_lin_vel_w = torch.cat(root_lin_vel_list, dim=0)
        self.root_ang_vel_w = torch.cat(root_ang_vel_list, dim=0)
        self.joint_pos_29 = torch.cat(joint_pos_list, dim=0)
        self.joint_vel_29 = torch.cat(joint_vel_list, dim=0)
        self.posture_ids = torch.cat(posture_list, dim=0)
        self.key_pos_h = torch.cat(key_pos_h_list, dim=0)
        self.vel_h_xy = torch.cat(vel_h_xy_list, dim=0)
        self.ang_vel_z = torch.cat(ang_vel_z_list, dim=0)
        self.ref_root_delta_4d = torch.cat(ref_r4_list, dim=0)

        self.active_indices = torch.tensor(self.spec.active_indices_in_29, dtype=torch.long, device=self.device)
        self.q0_29 = torch.tensor(self.spec.default_joint_pos_29, dtype=torch.float32, device=self.device)
        self.joint_pos_active = self.joint_pos_29.index_select(-1, self.active_indices)
        q_ref_rel_29 = self.joint_pos_29 - self.q0_29.unsqueeze(0)
        self.critic_ref_feat = torch.cat(
            (self.ref_root_delta_4d, q_ref_rel_29, self.vel_h_xy, self.ang_vel_z.unsqueeze(-1)), dim=-1
        )  # (N_total, 36)

        # Group clips by posture_id for equal-probability balanced RSI sampling
        self._posture_to_clips: dict[int, Tensor] = {}
        for pid in sorted(set(clip_postures)):
            cids = [i for i, cp in enumerate(clip_postures) if cp == pid]
            self._posture_to_clips[pid] = torch.tensor(cids, dtype=torch.long, device=self.device)
        self.available_postures: tuple[int, ...] = tuple(self._posture_to_clips.keys())

    def _flat_index(self, motion_ids: Tensor, time_steps: Tensor) -> Tensor:
        m = motion_ids.long().clamp(0, self.num_clips - 1)
        max_t = (self.clip_lengths[m] - 1).clamp_min(0)
        t = time_steps.long().clamp_min(0).minimum(max_t)
        return self.clip_starts[m] + t

    def get_reference_batch(self, motion_ids: Tensor, time_steps: Tensor) -> RefTrackerBatch:
        """Fetch batched reference targets for any shape of `(motion_ids, time_steps)`."""
        idx = self._flat_index(motion_ids, time_steps)
        return RefTrackerBatch(
            joint_pos_29=self.joint_pos_29[idx],
            joint_pos_active=self.joint_pos_active[idx],
            joint_vel_29=self.joint_vel_29[idx],
            root_pos_w=self.root_pos_w[idx],
            root_quat_w=self.root_quat_w[idx],
            root_z=self.root_pos_w[idx, 2],
            vel_h_xy=self.vel_h_xy[idx],
            ang_vel_z=self.ang_vel_z[idx],
            key_pos_h=self.key_pos_h[idx],
            ref_root_delta_4d=self.ref_root_delta_4d[idx],
            critic_ref_feat=self.critic_ref_feat[idx],
            posture_id=self.posture_ids[idx],
        )

    def get_states_71d(self, motion_ids: Tensor, time_steps: Tensor) -> Tensor:
        """Build 71-D reference physical states at `(motion_ids, time_steps)`."""
        idx = self._flat_index(motion_ids, time_steps)
        return pack_state_71d(
            self.root_pos_w[idx],
            self.root_quat_w[idx],
            self.joint_pos_29[idx],
            self.root_lin_vel_w[idx],
            self.root_ang_vel_w[idx],
            self.joint_vel_29[idx],
        )

    @torch.no_grad()
    def sample_rsi_frames(
        self,
        num_samples: int,
        min_remaining: int = 32,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Posture-balanced Reference State Initialization (equal probability across upright / crouch / sidestep).

        Returns `(motion_ids, time_steps, root_pose_7d, root_vel_6d, joint_pos_29, joint_vel_29, posture_ids)`.
        """
        n_pos = len(self.available_postures)
        chosen_p_idx = torch.randint(0, n_pos, (num_samples,), device=self.device)
        motion_ids = torch.empty((num_samples,), dtype=torch.long, device=self.device)
        for p_slot, pid in enumerate(self.available_postures):
            mask = chosen_p_idx == p_slot
            cnt = int(mask.sum().item())
            if cnt == 0:
                continue
            pool = self._posture_to_clips[pid]
            pick = pool[torch.randint(0, pool.shape[0], (cnt,), device=self.device)]
            motion_ids[mask] = pick

        max_starts = (self.clip_lengths[motion_ids] - max(1, int(min_remaining))).clamp_min(1)
        time_steps = (torch.rand((num_samples,), device=self.device) * max_starts.float()).long()
        idx = self._flat_index(motion_ids, time_steps)

        root_pose_7d = torch.cat((self.root_pos_w[idx], self.root_quat_w[idx]), dim=-1)
        root_vel_6d = torch.cat((self.root_lin_vel_w[idx], self.root_ang_vel_w[idx]), dim=-1)
        return (
            motion_ids,
            time_steps,
            root_pose_7d,
            root_vel_6d,
            self.joint_pos_29[idx],
            self.joint_vel_29[idx],
            self.posture_ids[idx],
        )


# ---------------------------------------------------------------------------
# Differentiable tracking reward & crouch-safe soft termination
# ---------------------------------------------------------------------------


def compute_tracker_reward_and_term(
    s_next: Tensor,
    fk: DifferentiableMjTreeKinematics,
    ref: RefTrackerBatch,
    action: Tensor,
    prev_action: Tensor,
    joint_lower_29: Tensor,
    joint_upper_29: Tensor,
    dt: float = 0.02,
) -> tuple[Tensor, Tensor]:
    """Compute fully differentiable whole-body tracking reward `r_t` and crouch-safe soft termination `p_term`.

    All reward terms are scaled by `dt = 0.02` (`MAX_STEP_REWARD = 0.09`).
    Termination uses `z_min = 0.34m` (G1) / `0.28m` (X2) and `R_22 < 0.35` (~69 deg) so deep crouch never trips.
    """
    p_w, q_wxyz, q_29, v_w, w_w, _ = unpack_state_71d(s_next)
    R_hat = quat_wxyz_to_rotmat(q_wxyz)
    H_hat = heading_rotmat(R_hat)

    fk_out = fk(p_w, R_hat, q_29)
    key_pos_h = mat_t_vec(H_hat.unsqueeze(-3), fk_out.body_pos_w - p_w.unsqueeze(-2))

    q_act = q_29.index_select(-1, fk.active_indices_in_29)
    D = float(fk.dof_mode)

    r_joint = 1.2 * torch.exp(-((q_act - ref.joint_pos_active) ** 2).sum(dim=-1) / (0.25 * D))
    key_mse = ((key_pos_h - ref.key_pos_h) ** 2).sum(dim=-1).mean(dim=-1)
    r_key_pos = 1.2 * torch.exp(-key_mse / 0.04)
    r_height = 0.8 * torch.exp(-((p_w[..., 2] - ref.root_z) ** 2) / 0.008)

    v_h = mat_t_vec(H_hat, v_w)
    r_vel = 0.8 * torch.exp(-((v_h[..., :2] - ref.vel_h_xy) ** 2).sum(dim=-1) / 0.20) + 0.5 * torch.exp(
        -((w_w[..., 2] - ref.ang_vel_z) ** 2) / 0.25
    )

    act_rate_pen = 0.02 * ((action - prev_action) ** 2).sum(dim=-1)
    q_over = F.relu(q_29 - joint_upper_29) + F.relu(joint_lower_29 - q_29)
    limit_pen = 1.0 * (q_over * q_over).sum(dim=-1)

    reward = float(dt) * (r_joint + r_key_pos + r_height + r_vel - act_rate_pen - limit_pen)

    z_min = 0.34 if fk.robot_name == "g1" else 0.28
    p_z = torch.sigmoid((z_min - p_w[..., 2]) / 0.02)
    p_tilt = torch.sigmoid((0.35 - R_hat[..., 2, 2]) / 0.04)
    p_term = 1.0 - (1.0 - p_z) * (1.0 - p_tilt)
    return reward, p_term


# ---------------------------------------------------------------------------
# GPU Sequence Replay Buffer
# ---------------------------------------------------------------------------


@dataclass
class WMSequenceBatch:
    """Contiguous episode transition windows of length `k <= seq_len` for autoregressive WM updates."""

    s_init: Tensor       # (B, 71)
    actions: Tensor      # (B, k, D)
    next_states: Tensor  # (B, k, 71)
    mask: Tensor         # (B, k) float in {0.0, 1.0}


@dataclass
class ImaginationStartBatch:
    """Alive real-env starting states guaranteed to have at least `H` remaining reference frames."""

    states: Tensor        # (B, 71)
    prev_actions: Tensor  # (B, D)
    motion_ids: Tensor    # (B,) long
    time_steps: Tensor    # (B,) long


class GPUSequenceReplayBuffer:
    """GPU ring buffer `(capacity, num_envs, ...)` storing pure-proprioceptive 71-D transitions."""

    def __init__(
        self,
        capacity: int,
        num_envs: int,
        action_dim: int,
        device: str | torch.device = "cuda",
    ) -> None:
        self.capacity = int(capacity)
        self.num_envs = int(num_envs)
        self.action_dim = int(action_dim)
        self.device = torch.device(device)

        self.states = torch.zeros((self.capacity, self.num_envs, STATE_DIM), dtype=torch.float32, device=self.device)
        self.next_states = torch.zeros((self.capacity, self.num_envs, STATE_DIM), dtype=torch.float32, device=self.device)
        self.actions = torch.zeros((self.capacity, self.num_envs, self.action_dim), dtype=torch.float32, device=self.device)
        self.prev_actions = torch.zeros((self.capacity, self.num_envs, self.action_dim), dtype=torch.float32, device=self.device)
        self.motion_ids = torch.zeros((self.capacity, self.num_envs), dtype=torch.int32, device=self.device)
        self.time_steps = torch.zeros((self.capacity, self.num_envs), dtype=torch.int32, device=self.device)
        self.ep_ids = torch.full((self.capacity, self.num_envs), -1, dtype=torch.int64, device=self.device)
        self.dones = torch.zeros((self.capacity, self.num_envs), dtype=torch.bool, device=self.device)
        self.valid = torch.zeros((self.capacity, self.num_envs), dtype=torch.bool, device=self.device)

        self.ptr: int = 0
        self.size: int = 0

    @torch.no_grad()
    def add(
        self,
        state: Tensor,
        action: Tensor,
        prev_action: Tensor,
        next_state: Tensor,
        motion_id: Tensor,
        time_step: Tensor,
        ep_id: Tensor,
        done: Tensor,
        valid: Tensor | None = None,
    ) -> None:
        idx = self.ptr
        done_b = done.bool()
        ep_i64 = ep_id.to(torch.int64)
        finite_ok = torch.isfinite(state).all(dim=-1) & torch.isfinite(next_state).all(dim=-1)
        valid_b = (ep_i64 >= 0) & (~done_b) & finite_ok
        if valid is not None:
            valid_b = valid_b & valid.bool()

        self.states[idx].copy_(state)
        self.actions[idx].copy_(action)
        self.prev_actions[idx].copy_(prev_action)
        self.next_states[idx].copy_(next_state)
        self.motion_ids[idx].copy_(motion_id.to(torch.int32))
        self.time_steps[idx].copy_(time_step.to(torch.int32))
        self.ep_ids[idx].copy_(ep_i64)
        self.dones[idx].copy_(done_b)
        self.valid[idx].copy_(valid_b)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _chronological_indices(self) -> Tensor:
        if self.size < self.capacity:
            return torch.arange(self.size, dtype=torch.long, device=self.device)
        return (torch.arange(self.capacity, dtype=torch.long, device=self.device) + self.ptr) % self.capacity

    @torch.no_grad()
    def sample_wm_sequences(self, batch_size: int, seq_len: int = 8) -> WMSequenceBatch | None:
        """Sample unbroken physical transition windows of length `k <= seq_len`."""
        if self.size < 1:
            return None
        chrono = self._chronological_indices()
        valid_chrono = self.valid[chrono]  # (S, N)
        max_k = min(int(seq_len), self.size)

        valid_pairs: Tensor | None = None
        eff_k = max_k
        for cand_k in range(max_k, 0, -1):
            num_starts = self.size - cand_k + 1
            pairs = valid_chrono[:num_starts].nonzero(as_tuple=False)
            if pairs.shape[0] > 0:
                valid_pairs = pairs
                eff_k = cand_k
                break

        if valid_pairs is None or valid_pairs.shape[0] == 0:
            return None

        pick = torch.randint(0, valid_pairs.shape[0], (batch_size,), device=self.device)
        chosen = valid_pairs[pick]
        start_pos = chosen[:, 0]
        env_ids = chosen[:, 1]

        offsets = torch.arange(eff_k, dtype=torch.long, device=self.device).unsqueeze(0)
        ring_idx = chrono[start_pos.unsqueeze(1) + offsets]  # (B, eff_k)
        env_exp = env_ids.unsqueeze(1).expand(-1, eff_k)

        ep_seq = self.ep_ids[ring_idx, env_exp]
        val_seq = self.valid[ring_idx, env_exp]

        alive = val_seq[:, 0]
        mask_list = [alive]
        for j in range(1, eff_k):
            alive = alive & val_seq[:, j] & (ep_seq[:, j] == ep_seq[:, 0])
            mask_list.append(alive)
        mask_bool = torch.stack(mask_list, dim=1)

        s_init = self.states[ring_idx[:, 0], env_ids]
        raw_actions = self.actions[ring_idx, env_exp]
        raw_next = self.next_states[ring_idx, env_exp]

        m_col = mask_bool.unsqueeze(-1)
        actions = torch.where(m_col, raw_actions, torch.zeros_like(raw_actions))
        next_states = torch.where(m_col, raw_next, s_init.unsqueeze(1).expand_as(raw_next))
        return WMSequenceBatch(s_init=s_init, actions=actions, next_states=next_states, mask=mask_bool.float())

    @torch.no_grad()
    def sample_imagination_starts(
        self,
        batch_size: int,
        motion_lengths: Tensor,
        horizon: int = 32,
    ) -> ImaginationStartBatch:
        """Sample alive states with at least `horizon` remaining frames in their reference clip."""
        if self.size < 1:
            raise RuntimeError("Replay buffer is empty.")
        chrono = self._chronological_indices()
        m_ids = self.motion_ids[chrono].long()
        t_steps = self.time_steps[chrono].long()
        rem_ok = (t_steps + int(horizon)) < motion_lengths.to(self.device)[m_ids]
        alive_grid = (
            (self.ep_ids[chrono] >= 0)
            & (~self.dones[chrono])
            & rem_ok
            & torch.isfinite(self.states[chrono]).all(dim=-1)
        )
        pairs = alive_grid.nonzero(as_tuple=False)
        if pairs.shape[0] == 0:
            # Fallback to any alive state if all buffered frames are near clip ends
            pairs = ((self.ep_ids[chrono] >= 0) & (~self.dones[chrono])).nonzero(as_tuple=False)
        if pairs.shape[0] == 0:
            raise RuntimeError("No valid alive starting states in replay buffer.")

        pick = pairs[torch.randint(0, pairs.shape[0], (batch_size,), device=self.device)]
        ring_t = chrono[pick[:, 0]]
        env_ids = pick[:, 1]
        return ImaginationStartBatch(
            states=self.states[ring_t, env_ids],
            prev_actions=self.prev_actions[ring_t, env_ids],
            motion_ids=self.motion_ids[ring_t, env_ids].long(),
            time_steps=self.time_steps[ring_t, env_ids].long(),
        )


# ---------------------------------------------------------------------------
# 32-Step BPTT SuperMimic Tracker Trainer
# ---------------------------------------------------------------------------


@dataclass
class SuperMimicTrackerCfg:
    """Hyperparameters for pure-proprioceptive SuperMimic 50Hz Universal Tracker training."""

    steps_per_env: int = 24
    replay_capacity: int = 256
    collect_det_frac: float = 0.25

    wm_hidden_dims: tuple[int, ...] = (1024, 1024, 1024)
    wm_seq_len: int = 8
    wm_updates_per_iter: int = 16
    wm_batch_size: int = 2048
    wm_lr: float = 1e-3

    policy_hidden_dims: tuple[int, ...] = (512, 256, 128)
    use_ref_residual: bool = True
    legs_use_residual: bool = False
    imagination_horizon: int = 32
    policy_updates_per_iter: int = 8
    policy_batch_size: int = 2048
    policy_lr: float = 3e-4
    policy_ema_decay: float = 0.995

    critic_hidden_dims: tuple[int, ...] = (512, 256, 128)
    critic_lr: float = 5e-4
    critic_epochs: int = 2
    critic_minibatches: int = 4

    gamma: float = 0.99
    lam: float = 0.95
    dt: float = 0.02
    max_grad_norm: float = 1.0
    init_explore_std: float = 0.20
    final_explore_std: float = 0.02
    wm_warmup_iters: int = 4
    compile_models: bool = False
    save_interval: int = 200


def _has_triton() -> bool:
    try:
        import triton  # noqa: F401
        return True
    except ImportError:
        return False


def _set_requires_grad(module: nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


class SuperMimicTrackerTrainer:
    """End-to-end 8-step WM + TwinCritic + 32-step Differentiable Imagination BPTT Trainer."""

    def __init__(
        self,
        spec: EmbodimentSpec,
        fk: DifferentiableMjTreeKinematics,
        motion_bank: MultiPostureMotionBank,
        num_envs: int,
        cfg: SuperMimicTrackerCfg | None = None,
        device: str | torch.device = "cuda",
    ) -> None:
        self.spec = spec
        self.fk = fk.to(device)
        self.motion_bank = motion_bank
        self.num_envs = int(num_envs)
        self.cfg = cfg or SuperMimicTrackerCfg()
        self.device = torch.device(device)

        self.max_step_reward: float = self.cfg.dt * MAX_STEP_REWARD_RATE
        self.v_max: float = self.max_step_reward / max(1e-6, 1.0 - self.cfg.gamma)

        self.world_model = ProprioWorldModel(
            spec=spec,
            hidden_dims=self.cfg.wm_hidden_dims,
            dt=self.cfg.dt,
        ).to(self.device)
        self.policy = SuperMimicTrackerPolicy(
            spec=spec,
            hidden_dims=self.cfg.policy_hidden_dims,
            use_ref_residual=self.cfg.use_ref_residual,
            legs_use_residual=self.cfg.legs_use_residual,
        ).to(self.device)
        self.critic = TwinSuperMimicCritic(
            ref_feat_dim=CRITIC_REF_FEAT_DIM,
            hidden_dims=self.cfg.critic_hidden_dims,
            v_max=self.v_max,
        ).to(self.device)

        # Polyak EMA shadow policy for low-jitter deployment & export
        self.ema_policy = copy.deepcopy(self.policy).to(self.device)
        self.ema_policy.eval()
        _set_requires_grad(self.ema_policy, False)

        self.wm_opt = torch.optim.AdamW(self.world_model.parameters(), lr=self.cfg.wm_lr, weight_decay=1e-5)
        self.policy_opt = torch.optim.AdamW(self.policy.parameters(), lr=self.cfg.policy_lr, weight_decay=1e-5)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=self.cfg.critic_lr, weight_decay=1e-5)

        self.replay = GPUSequenceReplayBuffer(
            capacity=self.cfg.replay_capacity,
            num_envs=self.num_envs,
            action_dim=spec.num_actions,
            device=self.device,
        )

        self.default_active_pos = torch.tensor(spec.default_active_pos, dtype=torch.float32, device=self.device)
        self.active_indices_in_29 = torch.tensor(spec.active_indices_in_29, dtype=torch.long, device=self.device)
        self.joint_lower_29 = torch.tensor(spec.joint_lower_29, dtype=torch.float32, device=self.device)
        self.joint_upper_29 = torch.tensor(spec.joint_upper_29, dtype=torch.float32, device=self.device)
        self.q0_29 = torch.tensor(spec.default_joint_pos_29, dtype=torch.float32, device=self.device)

        self.det_env_count: int = int(self.num_envs * self.cfg.collect_det_frac)
        self._wm_loss_fn = self._wm_window_loss_core
        self._bptt_rollout_fn = self._imagination_rollout_core
        if self.cfg.compile_models:
            self.enable_compile()

    def enable_compile(self) -> None:
        """Enable PyTorch 2.7 `torch.compile` fusion for WM multi-step loss and 32-step BPTT rollout."""
        if not hasattr(torch, "compile"):
            return
        if self.device.type != "cuda" or not _has_triton():
            print("[SuperMimic Tracker] INFO: CUDA Triton unavailable; running WM & BPTT kernels in eager mode.")
            return
        self._wm_loss_fn = torch.compile(self._wm_window_loss_core, dynamic=False, mode="default")
        self._bptt_rollout_fn = torch.compile(self._imagination_rollout_core, dynamic=False, mode="default")
        print("[SuperMimic Tracker] Enabled torch.compile for 8-step WM loss and 32-step BPTT imagination.")

    def build_tracker_obs(self, s_t: Tensor, prev_action: Tensor, ref: RefTrackerBatch) -> Tensor:
        """Differentiably construct exact `10 + 4*D` `universal_tracker` observation via `obs_builder.build_obs_torch`."""
        _, q_wxyz, q_29, _, w_w, qd_29 = unpack_state_71d(s_t)
        R_t = quat_wxyz_to_rotmat(q_wxyz)
        ang_vel_b = mat_t_vec(R_t, w_w)
        # World gravity is (0, 0, -1), so R_t^T @ [0, 0, -1] = -R_t[..., 2, :]
        projected_gravity_b = -R_t[..., 2, :]
        q_act = q_29.index_select(-1, self.active_indices_in_29)
        qd_act = qd_29.index_select(-1, self.active_indices_in_29)
        return build_obs_torch(
            self.spec,
            "universal_tracker",
            ang_vel_b,
            projected_gravity_b,
            q_act,
            qd_act,
            prev_action,
            ref_root_delta_4d=ref.ref_root_delta_4d,
            ref_joint_pos_active=ref.joint_pos_active,
            default_active_pos=self.default_active_pos,
        )

    def build_critic_input(self, s_t: Tensor, ref: RefTrackerBatch) -> Tensor:
        """Concatenate SE(2) state feature `phi(s_t)` (71D) and reference feature `ref_feat_t` (36D)."""
        phi = extract_se2_state_features(s_t, self.q0_29)
        return torch.cat((phi, ref.critic_ref_feat), dim=-1)

    def compute_step_reward_and_term(
        self, s_next: Tensor, ref: RefTrackerBatch, action: Tensor, prev_action: Tensor
    ) -> tuple[Tensor, Tensor]:
        return compute_tracker_reward_and_term(
            s_next=s_next,
            fk=self.fk,
            ref=ref,
            action=action,
            prev_action=prev_action,
            joint_lower_29=self.joint_lower_29,
            joint_upper_29=self.joint_upper_29,
            dt=self.cfg.dt,
        )

    @torch.no_grad()
    def select_collect_actions(
        self,
        obs: Tensor,
        iteration: int,
        max_iterations: int,
        update_rms: bool = True,
    ) -> Tensor:
        """Mixed collection policy: first `collect_det_frac` (25%) deterministic, remaining 75% annealed Gaussian."""
        if update_rms:
            self.policy.update_obs_rms(obs)
        self.policy.eval()
        mean_act = self.policy(obs)
        progress = min(1.0, max(0.0, float(iteration) / float(max(1, max_iterations - 1))))
        std = self.cfg.init_explore_std * (1.0 - progress) + self.cfg.final_explore_std * progress
        noise = torch.randn_like(mean_act) * std
        if self.det_env_count > 0:
            noise[: self.det_env_count] = 0.0
        return (mean_act + noise).clamp(-6.0, 6.0)

    @torch.no_grad()
    def update_ema_policy(self) -> None:
        d = float(self.cfg.policy_ema_decay)
        for p_e, p_l in zip(self.ema_policy.parameters(), self.policy.parameters()):
            p_e.lerp_(p_l, 1.0 - d)
        for b_e, b_l in zip(self.ema_policy.buffers(), self.policy.buffers()):
            b_e.copy_(b_l)

    # ------------------------------------------------------------------
    # Phase 1: 8-step autoregressive world model update
    # ------------------------------------------------------------------

    def _wm_window_loss_core(
        self, s_init: Tensor, actions: Tensor, next_states: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        eff_k = int(actions.shape[1])
        s_cur = s_init
        nom_std = self.world_model.nom_std()
        loss_sum = s_init.new_zeros(())
        pos_err_mm = s_init.new_zeros(())

        for t in range(eff_k):
            m_t = mask[:, t]
            s_pred = self.world_model.step(s_cur, actions[:, t], dt=self.cfg.dt)
            err_70 = compute_local_state_error(s_pred, next_states[:, t])
            norm_err = err_70 / nom_std
            step_huber = F.smooth_l1_loss(norm_err, torch.zeros_like(norm_err), beta=1.0, reduction="none").mean(dim=-1)
            denom = m_t.sum().clamp_min(1.0)
            loss_sum = loss_sum + (step_huber * m_t).sum() / denom
            pos_err_mm = (err_70[:, :3].norm(dim=-1) * m_t).sum() / denom * 1000.0
            s_cur = torch.where((m_t > 0.5).unsqueeze(-1), s_pred, s_init)

        return loss_sum / float(eff_k), pos_err_mm.detach()

    def update_world_model(
        self,
        num_updates: int | None = None,
        explicit_batch: WMSequenceBatch | None = None,
    ) -> dict[str, float]:
        """Train `ProprioWorldModel` via `wm_seq_len=8`-step autoregressive SE(2) Huber rollout."""
        self.world_model.train()
        n_upd = self.cfg.wm_updates_per_iter if num_updates is None else int(num_updates)
        losses: list[float] = []
        pos_errs: list[float] = []

        for _ in range(n_upd):
            batch = (
                explicit_batch
                if explicit_batch is not None
                else self.replay.sample_wm_sequences(self.cfg.wm_batch_size, seq_len=self.cfg.wm_seq_len)
            )
            if batch is None:
                continue
            fn = self._wm_loss_fn if int(batch.actions.shape[1]) == self.cfg.wm_seq_len else self._wm_window_loss_core
            loss, pos_mm = fn(batch.s_init, batch.actions, batch.next_states, batch.mask)
            self.wm_opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(self.world_model.parameters(), self.cfg.max_grad_norm)
            if torch.isfinite(grad_norm):
                self.wm_opt.step()
            else:
                self.wm_opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach().item()))
            pos_errs.append(float(pos_mm.item()))

        if not losses:
            return {}
        return {
            "wm/loss": float(sum(losses) / len(losses)),
            "wm/pos_err_mm": float(sum(pos_errs) / len(pos_errs)),
        }

    # ------------------------------------------------------------------
    # Phase 2: Twin Critic update on clipped real returns [0, V_max]
    # ------------------------------------------------------------------

    def update_critic(self, critic_inputs: Tensor, returns: Tensor) -> dict[str, float]:
        """Regress dual-head critic onto real GAE returns clamped inside reachable `[0, V_max]`."""
        self.critic.train()
        self.critic.update_rms(critic_inputs)
        targets = returns.detach().clamp(0.0, self.v_max)
        n = int(critic_inputs.shape[0])
        mb = max(32, n // max(1, self.cfg.critic_minibatches))
        loss_vals: list[float] = []

        for _ in range(self.cfg.critic_epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                v1, v2 = self.critic.forward_raw(critic_inputs[idx])
                t_mb = targets[idx]
                loss = 0.5 * (F.smooth_l1_loss(v1, t_mb, beta=1.0) + F.smooth_l1_loss(v2, t_mb, beta=1.0))
                self.critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm)
                if torch.isfinite(grad_norm):
                    self.critic_opt.step()
                else:
                    self.critic_opt.zero_grad(set_to_none=True)
                loss_vals.append(float(loss.detach().item()))

        return {"critic/loss": float(sum(loss_vals) / max(1, len(loss_vals)))}

    # ------------------------------------------------------------------
    # Phase 3: 32-step differentiable imagination BPTT policy update
    # ------------------------------------------------------------------

    def _imagination_rollout_core(
        self,
        s_init: Tensor,
        prev_action_init: Tensor,
        ref_joint_pos_active: Tensor,  # (B, H, D)
        ref_root_z: Tensor,            # (B, H)
        ref_vel_h_xy: Tensor,          # (B, H, 2)
        ref_ang_vel_z: Tensor,         # (B, H)
        ref_key_pos_h: Tensor,         # (B, H, K, 3)
        ref_root_delta_4d: Tensor,     # (B, H, 4)
        ref_critic_tail: Tensor,       # (B, 36)
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Pure-tensor H=32 step imagination BPTT kernel (zero Dynamo graph breaks)."""
        H = int(ref_root_z.shape[1])
        s_cur = s_init
        prev_a = prev_action_init
        alive_w = torch.ones((s_init.shape[0],), dtype=torch.float32, device=s_init.device)
        ret = torch.zeros_like(alive_w)
        discount = 1.0
        mean_p_term = s_init.new_zeros(())

        for h in range(H):
            _, q_wxyz, q_29, _, w_w, qd_29 = unpack_state_71d(s_cur)
            R_t = quat_wxyz_to_rotmat(q_wxyz)
            obs_h = build_obs_torch(
                self.spec,
                "universal_tracker",
                mat_t_vec(R_t, w_w),
                -R_t[..., 2, :],
                q_29.index_select(-1, self.active_indices_in_29),
                qd_29.index_select(-1, self.active_indices_in_29),
                prev_a,
                ref_root_delta_4d=ref_root_delta_4d[:, h],
                ref_joint_pos_active=ref_joint_pos_active[:, h],
                default_active_pos=self.default_active_pos,
            )
            a_h = self.policy(obs_h)
            s_next = self.world_model.step(s_cur, a_h, dt=self.cfg.dt)

            ref_h = RefTrackerBatch(
                joint_pos_29=s_next[:, 7:36],  # unused in reward
                joint_pos_active=ref_joint_pos_active[:, h],
                joint_vel_29=s_next[:, 42:71],  # unused in reward
                root_pos_w=s_next[:, 0:3],
                root_quat_w=s_next[:, 3:7],
                root_z=ref_root_z[:, h],
                vel_h_xy=ref_vel_h_xy[:, h],
                ang_vel_z=ref_ang_vel_z[:, h],
                key_pos_h=ref_key_pos_h[:, h],
                ref_root_delta_4d=ref_root_delta_4d[:, h],
                critic_ref_feat=ref_critic_tail,
                posture_id=s_init.new_zeros((s_init.shape[0],), dtype=torch.long),
            )
            r_h, p_term_h = self.compute_step_reward_and_term(s_next, ref_h, a_h, prev_a)
            ret = ret + alive_w * (discount * r_h)
            alive_w = alive_w * (1.0 - p_term_h)
            discount = discount * self.cfg.gamma
            mean_p_term = mean_p_term + p_term_h.mean().detach()

            s_cur = s_next
            prev_a = a_h

        # Terminal tail bootstrap via frozen TwinCritic mean (clamped in [0, V_max])
        phi_tail = extract_se2_state_features(s_cur, self.q0_29)
        critic_in_tail = torch.cat((phi_tail, ref_critic_tail), dim=-1)
        v_tail = self.critic(critic_in_tail, pessimistic=False)
        ret = ret + alive_w * (discount * v_tail)

        # Do NOT divide loss by H so gradient norm clipping stays well-scaled
        policy_loss = -ret.mean()
        return policy_loss, ret.mean().detach(), mean_p_term / float(H)

    def update_policy_bptt(
        self,
        num_updates: int | None = None,
        batch_size: int | None = None,
    ) -> dict[str, float]:
        """Run H=32 step differentiable imagination BPTT through frozen WM & TwinCritic."""
        self.policy.train()
        self.world_model.eval()
        self.critic.eval()
        _set_requires_grad(self.world_model, False)
        _set_requires_grad(self.critic, False)

        n_upd = self.cfg.policy_updates_per_iter if num_updates is None else int(num_updates)
        B = self.cfg.policy_batch_size if batch_size is None else int(batch_size)
        H = int(self.cfg.imagination_horizon)
        h_offsets = torch.arange(H, dtype=torch.long, device=self.device).unsqueeze(0)

        losses: list[float] = []
        rets: list[float] = []
        pterms: list[float] = []
        grad_norms: list[float] = []

        try:
            for _ in range(n_upd):
                starts = self.replay.sample_imagination_starts(
                    B, motion_lengths=self.motion_bank.clip_lengths, horizon=H
                )
                with torch.no_grad():
                    m_seq = starts.motion_ids.unsqueeze(1).expand(-1, H)
                    t_seq = starts.time_steps.unsqueeze(1) + h_offsets
                    ref_seq = self.motion_bank.get_reference_batch(m_seq, t_seq)
                    ref_tail = self.motion_bank.get_reference_batch(starts.motion_ids, starts.time_steps + H)

                policy_loss, mean_ret, mean_pterm = self._bptt_rollout_fn(
                    starts.states,
                    starts.prev_actions,
                    ref_seq.joint_pos_active,
                    ref_seq.root_z,
                    ref_seq.vel_h_xy,
                    ref_seq.ang_vel_z,
                    ref_seq.key_pos_h,
                    ref_seq.ref_root_delta_4d,
                    ref_tail.critic_ref_feat,
                )

                self.policy_opt.zero_grad(set_to_none=True)
                policy_loss.backward()
                gn = nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
                if torch.isfinite(gn):
                    self.policy_opt.step()
                    self.update_ema_policy()
                    grad_norms.append(float(gn.item()))
                else:
                    self.policy_opt.zero_grad(set_to_none=True)

                losses.append(float(policy_loss.detach().item()))
                rets.append(float(mean_ret.item()))
                pterms.append(float(mean_pterm.item()))
        finally:
            _set_requires_grad(self.world_model, True)
            _set_requires_grad(self.critic, True)

        return {
            "policy/loss": float(sum(losses) / max(1, len(losses))),
            "policy/imag_return": float(sum(rets) / max(1, len(rets))),
            "policy/mean_p_term": float(sum(pterms) / max(1, len(pterms))),
            "policy/grad_norm": float(sum(grad_norms) / max(1, len(grad_norms))),
        }

    # ------------------------------------------------------------------
    # Checkpointing & Deployment Export (JIT / ONNX / Metadata)
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str | Path, iteration: int = 0) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "checkpoint_type": "supermimic_tracker",
            "iteration": int(iteration),
            "robot_name": self.spec.robot_name,
            "dof_mode": self.spec.dof_mode,
            "obs_mode": "universal_tracker",
            "obs_dim": self.policy.obs_dim,
            "action_dim": self.policy.action_dim,
            "hidden_dims": list(self.policy.hidden_dims),
            "use_ref_residual": self.policy.use_ref_residual,
            "legs_use_residual": self.policy.legs_use_residual,
            "active_joint_names": list(self.spec.active_joint_names),
            "policy_state_dict": self.ema_policy.state_dict(),
            "raw_policy_state_dict": self.policy.state_dict(),
            "world_model_state_dict": self.world_model.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "wm_opt_state_dict": self.wm_opt.state_dict(),
            "policy_opt_state_dict": self.policy_opt.state_dict(),
            "critic_opt_state_dict": self.critic_opt.state_dict(),
            "cfg": asdict(self.cfg),
        }
        torch.save(payload, ckpt_path)
        return ckpt_path

    def load_checkpoint(self, path: str | Path, load_optimizers: bool = True) -> int:
        payload = torch.load(str(path), map_location=self.device, weights_only=False)
        raw_sd = payload.get("raw_policy_state_dict", payload["policy_state_dict"])
        self.policy.load_state_dict(raw_sd, strict=True)
        self.ema_policy.load_state_dict(payload["policy_state_dict"], strict=True)
        if "world_model_state_dict" in payload:
            self.world_model.load_state_dict(payload["world_model_state_dict"], strict=True)
        if "critic_state_dict" in payload:
            self.critic.load_state_dict(payload["critic_state_dict"], strict=True)
        if load_optimizers:
            if "wm_opt_state_dict" in payload:
                self.wm_opt.load_state_dict(payload["wm_opt_state_dict"])
            if "policy_opt_state_dict" in payload:
                self.policy_opt.load_state_dict(payload["policy_opt_state_dict"])
            if "critic_opt_state_dict" in payload:
                self.critic_opt.load_state_dict(payload["critic_opt_state_dict"])
        return int(payload.get("iteration", 0))

    def export_policy(self, out_dir: str | Path, use_ema: bool = True) -> dict[str, Path]:
        """Export self-contained single-input `obs -> actions` `policy_jit.pt`, optional `policy.onnx`, and `deploy_meta.json`."""
        export_dir = Path(out_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        src_policy = self.ema_policy if use_ema else self.policy
        deploy_mod = copy.deepcopy(src_policy).cpu().eval()
        for p in deploy_mod.parameters():
            p.requires_grad_(False)

        artifacts: dict[str, Path] = {}

        jit_path = export_dir / "policy_jit.pt"
        scripted = torch.jit.script(deploy_mod)
        scripted.save(str(jit_path))
        artifacts["jit"] = jit_path

        # Pure NumPy export when no reference residual shortcut is present (folding obs_rms into layer 0)
        if not deploy_mod.use_ref_residual:
            np_dict: dict[str, np.ndarray] = {}
            mean_np = deploy_mod.obs_rms.mean.detach().cpu().numpy().astype(np.float32)
            std_np = np.sqrt(deploy_mod.obs_rms.var.detach().cpu().numpy().astype(np.float32) + deploy_mod.obs_rms.eps)
            layer_idx = 0
            for mod in deploy_mod.mlp:
                if isinstance(mod, nn.Linear):
                    w = mod.weight.detach().cpu().numpy().astype(np.float32)
                    b = mod.bias.detach().cpu().numpy().astype(np.float32)
                    if layer_idx == 0:
                        w = w / std_np[None, :]
                        b = b - (w @ mean_np)
                    np_dict[f"w_{layer_idx}"] = w
                    np_dict[f"b_{layer_idx}"] = b
                    layer_idx += 1
            np_dict["num_layers"] = np.array([layer_idx], dtype=np.int64)
            npz_path = export_dir / "policy_mlp_numpy.npz"
            np.savez_compressed(npz_path, **np_dict)
            artifacts["numpy"] = npz_path

        onnx_path = export_dir / "policy.onnx"
        try:
            import onnx  # noqa: F401

            dummy = torch.zeros(1, deploy_mod.obs_dim, dtype=torch.float32)
            torch.onnx.export(
                deploy_mod,
                dummy,
                str(onnx_path),
                export_params=True,
                opset_version=17,
                input_names=["obs"],
                output_names=["actions"],
                dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
            )
            artifacts["onnx"] = onnx_path
        except ImportError:
            pass

        meta = {
            "policy_type": "supermimic_tracker",
            "robot_name": self.spec.robot_name,
            "dof_mode": self.spec.dof_mode,
            "obs_mode": "universal_tracker",
            "obs_dim": deploy_mod.obs_dim,
            "action_dim": deploy_mod.action_dim,
            "activation": "elu",
            "use_ref_residual": deploy_mod.use_ref_residual,
            "legs_use_residual": deploy_mod.legs_use_residual,
            "canonical_29dof_joints": list(CANONICAL_29DOF_JOINTS),
            "active_joint_names": list(self.spec.active_joint_names),
            "extra_locked_joints": list(self.spec.extra_locked_joints),
            "default_joint_pos_29": self.spec.default_joint_pos_29.tolist(),
            "stiffness_29": self.spec.stiffness_29.tolist(),
            "damping_29": self.spec.damping_29.tolist(),
            "effort_limit_29": self.spec.effort_limit_29.tolist(),
            "action_scale_29": self.spec.action_scale_29.tolist(),
        }
        meta_path = export_dir / "deploy_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        artifacts["meta"] = meta_path
        return artifacts
