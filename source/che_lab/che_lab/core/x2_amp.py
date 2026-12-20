"""X2-only AMP features and temporal expert samples, independent of Isaac Sim."""
from __future__ import annotations

import numpy as np
import torch

from beyondAMP.motion.motion_dataset import MotionDataset
from .perception import quat_wxyz_to_yaw_torch


X2_TERMS = ["joint_pos_rel", "joint_vel_rel", "base_lin_vel", "base_ang_vel",
            "anchor_height", "projected_gravity", "posture_onehot", "feet"]


def foot_features(root_pos_w, yaw, foot_pos_w, foot_vel_w):
    """Left then right in each block. Flat ground, X2 ankle origin 73 mm above sole."""
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]

    def heading(v):
        x, y, z = v.unbind(-1)
        return torch.stack((c * x + s * y, c * y - s * x, z), -1).flatten(1)

    height = foot_pos_w[..., 2] - .073
    # Both sources use this continuous proxy. Never train on force bits vs authored labels.
    support = (1. - height.abs() / .025).clamp(0., 1.)
    support = support * (1. - foot_vel_w[..., 2].abs() / .3).clamp(0., 1.)
    return torch.cat((heading(foot_pos_w - root_pos_w[:, None]), heading(foot_vel_w),
                      height, support), dim=-1)


class X2MotionDataset(MotionDataset):
    """Pair (t-8,t-4,t) with (t-7,t-3,t+1), covering 180 ms at 50 Hz."""

    history_offsets = (8, 4, 0)

    def _build_transition_indices(self, traj_lengths, device):
        lag = max(self.history_offsets)
        if not traj_lengths or min(traj_lengths) <= lag + 1:
            raise ValueError("X2 AMP needs at least ten frames per clip")
        indices = []
        start = 0
        for n in traj_lengths:
            indices.append(torch.arange(start + lag, start + n - 1))
            start += n
        t = torch.cat(indices).to(device)
        return t, t + 1

    @property
    def feet(self):
        return foot_features(self.anchor_pos_w, quat_wxyz_to_yaw_torch(self.anchor_quat_w),
                             self.body_pos_w_all[:, self.body_indexes],
                             self.body_lin_vel_w_all[:, self.body_indexes])

    def init_observation_dims(self):
        commands = []
        for path, length, fps in zip(self.motion_files, self._traj_lengths, self.fps_list):
            with np.load(path, allow_pickle=False) as clip:
                if (fps != 50 or "commands_5d" not in clip or "body_names" not in clip
                        or not {self.anchor_name, *self.target_body_names}.issubset(clip["body_names"])):
                    raise ValueError(f"Expected 50 Hz X2 v2 motion with pelvis, feet and commands: {path}")
                commands.append(clip["commands_5d"].reshape(length, 5))
        self.reset_commands = torch.as_tensor(np.concatenate(commands), device=self.device, dtype=torch.float32)
        if not torch.isfinite(self.reset_commands).all() or not torch.equal(
                self.reset_commands[:, 4], self.posture_ids.float()):
            raise ValueError("X2 reference reset commands do not match posture labels")
        parts = [getattr(self, name) for name in self.observation_terms]
        self.frames = torch.cat(parts, dim=-1)
        self.observation_dims = [part.shape[-1] for part in parts] * len(self.history_offsets)
        self.observation_dim = sum(self.observation_dims)
        self._offsets = torch.tensor(self.history_offsets, device=self.device)

    def build_transition(self, t, tp1):
        def stack(ids):
            return self.frames[ids[:, None] - self._offsets].flatten(1)
        return stack(t), stack(tp1)
