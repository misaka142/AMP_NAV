from __future__ import annotations

from dataclasses import MISSING
import os
from typing import List, Sequence

import numpy as np
import torch

try:
    from isaaclab.utils import configclass
except ImportError:
    from dataclasses import dataclass as _dataclass, field as _field

    def _missing_factory():
        return MISSING

    def configclass(cls):  # type: ignore[no-redef]
        for name, value in list(cls.__dict__.items()):
            if value is MISSING:
                setattr(cls, name, _field(default_factory=_missing_factory))
        return _dataclass(cls)

from .motion_transition import MotionTransition
from .utils.math import quat_apply, quat_apply_inverse, quat_conjugate


class MotionDataset:
    """Load multiple `.npz` motion files and build `(s_t, s_{t+1})` AMP expert transitions.

    Enhanced in CHE over upstream `beyondAMP`:
    1. Automatic joint-name & body-name permutation matching (`joint_names` / `body_names` stored in `.npz`
       are mapped cleanly to IsaacLab BFS order, MuJoCo DFS order, or 23-DoF wrist-frozen subsets).
    2. Exact `joint_pos_rel = joint_pos - default_joint_pos` alignment with policy `mdp.joint_pos_rel`.
    3. Multi-posture conditioning attributes (`posture_onehot`, `pelvis_height`, `projected_gravity`)
       and optional posture-balanced expert batch sampling (`balance_postures=True`).
    """

    def __init__(
        self,
        cfg: MotionDatasetCfg,
        env,
        device: str = "cpu",
    ):
        self.cfg = cfg
        self.env = env
        self.device = device
        self.robot = env.scene[cfg.asset_name]
        self.motion_files = list(cfg.motion_files)
        self.observation_terms = list(cfg.amp_obs_terms)

        # Target active joint names from robot or explicit subset in cfg
        target_joint_names = (
            list(cfg.joint_names)
            if getattr(cfg, "joint_names", None) is not None
            else list(self.robot.joint_names)
        )
        self.target_joint_names = target_joint_names
        robot_j_ids, _ = self.robot.find_joints(target_joint_names, preserve_order=True)
        self.robot_joint_ids = torch.tensor(robot_j_ids, dtype=torch.long, device=device)
        self.default_joint_pos = self.robot.data.default_joint_pos[0, self.robot_joint_ids].to(device).unsqueeze(0)

        self.target_body_names = list(cfg.body_names)
        self.anchor_name = cfg.anchor_name
        self.robot_all_body_names = list(self.robot.body_names)

        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.target_body_names, preserve_order=True)[0],
            dtype=torch.long,
            device=device,
        )
        anchor_ids = self.robot.find_bodies([self.anchor_name], preserve_order=True)[0]
        self.anchor_index = int(anchor_ids[0])

        self.load_motions()
        self.init_observation_dims()

    def load_motions(self):
        joint_pos_list = []
        joint_vel_list = []
        body_pos_w_list = []
        body_quat_w_list = []
        body_lin_vel_w_list = []
        body_ang_vel_w_list = []
        posture_id_list = []
        fps_list = []
        traj_lengths = []

        num_robot_bodies = len(self.robot_all_body_names)

        for f in self.motion_files:
            assert os.path.isfile(f), f"Invalid motion file: {f}"
            data = np.load(f, allow_pickle=False)

            fps_list.append(float(np.asarray(data["fps"]).reshape(-1)[0]))
            jp = np.asarray(data["joint_pos"], dtype=np.float32)
            jv = np.asarray(data["joint_vel"], dtype=np.float32)
            traj_len = jp.shape[0]
            traj_lengths.append(traj_len)

            # Align joint ordering by explicit names if provided in `.npz`
            if "joint_names" in data.files:
                file_jnames = [str(x) for x in data["joint_names"].tolist()]
                j_map = {n: i for i, n in enumerate(file_jnames)}
                j_perm = [j_map[n] for n in self.target_joint_names]
                jp = jp[:, j_perm]
                jv = jv[:, j_perm]
            elif jp.shape[1] != len(self.target_joint_names):
                jp = jp[:, self.robot_joint_ids.cpu().numpy()]
                jv = jv[:, self.robot_joint_ids.cpu().numpy()]

            bp = np.asarray(data["body_pos_w"], dtype=np.float32)
            bq = np.asarray(data["body_quat_w"], dtype=np.float32)
            blv = np.asarray(data["body_lin_vel_w"], dtype=np.float32)
            bav = np.asarray(data["body_ang_vel_w"], dtype=np.float32)

            if "body_names" in data.files:
                file_bnames = [str(x) for x in data["body_names"].tolist()]
                b_map = {n: i for i, n in enumerate(file_bnames)}
                aligned_bp = np.zeros((traj_len, num_robot_bodies, 3), dtype=np.float32)
                aligned_bq = np.zeros((traj_len, num_robot_bodies, 4), dtype=np.float32)
                aligned_bq[..., 0] = 1.0
                aligned_blv = np.zeros((traj_len, num_robot_bodies, 3), dtype=np.float32)
                aligned_bav = np.zeros((traj_len, num_robot_bodies, 3), dtype=np.float32)
                for rb_idx, rb_name in enumerate(self.robot_all_body_names):
                    if rb_name in b_map:
                        src_i = b_map[rb_name]
                        aligned_bp[:, rb_idx] = bp[:, src_i]
                        aligned_bq[:, rb_idx] = bq[:, src_i]
                        aligned_blv[:, rb_idx] = blv[:, src_i]
                        aligned_bav[:, rb_idx] = bav[:, src_i]
                bp, bq, blv, bav = aligned_bp, aligned_bq, aligned_blv, aligned_bav

            if "posture_id" in data.files:
                pid = np.asarray(data["posture_id"], dtype=np.int64).reshape(traj_len)
            else:
                pid = np.zeros((traj_len,), dtype=np.int64)

            joint_pos_list.append(torch.tensor(jp, dtype=torch.float32))
            joint_vel_list.append(torch.tensor(jv, dtype=torch.float32))
            body_pos_w_list.append(torch.tensor(bp, dtype=torch.float32))
            body_quat_w_list.append(torch.tensor(bq, dtype=torch.float32))
            body_lin_vel_w_list.append(torch.tensor(blv, dtype=torch.float32))
            body_ang_vel_w_list.append(torch.tensor(bav, dtype=torch.float32))
            posture_id_list.append(torch.tensor(pid, dtype=torch.long))

        self.joint_pos = torch.cat(joint_pos_list, dim=0).to(self.device)
        self.joint_vel = torch.cat(joint_vel_list, dim=0).to(self.device)
        self.body_pos_w_all = torch.cat(body_pos_w_list, dim=0).to(self.device)
        self.body_quat_w_all = torch.cat(body_quat_w_list, dim=0).to(self.device)
        self.body_lin_vel_w_all = torch.cat(body_lin_vel_w_list, dim=0).to(self.device)
        self.body_ang_vel_w_all = torch.cat(body_ang_vel_w_list, dim=0).to(self.device)
        self.posture_ids = torch.cat(posture_id_list, dim=0).to(self.device)

        self._traj_lengths = traj_lengths
        self.total_dataset_size = sum(traj_lengths)
        self.fps_list = fps_list
        self.index_t, self.index_tp1 = self._build_transition_indices(traj_lengths, self.device)

        # Build inverse-frequency transition sampling weights across posture classes when enabled
        trans_postures = self.posture_ids[self.index_t]
        unique_p = torch.unique(trans_postures)
        self._posture_sample_weights = torch.ones(len(self.index_t), dtype=torch.float32, device=self.device)
        if getattr(self.cfg, "balance_postures", False) and unique_p.numel() > 1:
            for p_val in unique_p:
                mask = trans_postures == p_val
                cnt = float(mask.sum().item())
                self._posture_sample_weights[mask] = 1.0 / max(cnt, 1.0)
        self._posture_sample_weights /= self._posture_sample_weights.sum().clamp(min=1e-9)

    # ----------------------- Property API -----------------------

    @property
    def joint_pos_rel(self) -> torch.Tensor:
        return self.joint_pos - self.default_joint_pos

    @property
    def joint_vel_rel(self) -> torch.Tensor:
        return self.joint_vel

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self.body_pos_w_all[:, self.body_indexes].reshape(self.total_dataset_size, -1)

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self.body_quat_w_all[:, self.body_indexes].reshape(self.total_dataset_size, -1)

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self.body_lin_vel_w_all[:, self.body_indexes].reshape(self.total_dataset_size, -1)

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self.body_ang_vel_w_all[:, self.body_indexes].reshape(self.total_dataset_size, -1)

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self.body_pos_w_all[:, self.anchor_index]

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.body_quat_w_all[:, self.anchor_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.body_lin_vel_w_all[:, self.anchor_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.body_ang_vel_w_all[:, self.anchor_index]

    @property
    def anchor_height(self) -> torch.Tensor:
        return self.anchor_pos_w[:, 2:3]

    @property
    def projected_gravity(self) -> torch.Tensor:
        g_w = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=self.device).expand(
            self.total_dataset_size, 3
        )
        return quat_apply_inverse(self.anchor_quat_w, g_w)

    @property
    def posture_onehot(self) -> torch.Tensor:
        num_classes = int(getattr(self.cfg, "num_postures", 3))
        clamped = self.posture_ids.clamp(0, num_classes - 1)
        return torch.nn.functional.one_hot(clamped, num_classes=num_classes).to(torch.float32)

    @property
    def body_pos_b(self) -> torch.Tensor:
        pos_w = self.body_pos_w_all[:, self.body_indexes]
        anchor_pos = self.anchor_pos_w.unsqueeze(1).expand_as(pos_w)
        anchor_quat = self.anchor_quat_w.unsqueeze(1).expand(pos_w.shape[0], pos_w.shape[1], 4)
        rel = pos_w - anchor_pos
        rel_local = quat_apply_inverse(anchor_quat.reshape(-1, 4), rel.reshape(-1, 3))
        return rel_local.reshape(self.total_dataset_size, -1)

    @property
    def body_quat_b(self) -> torch.Tensor:
        q_body = self.body_quat_w_all[:, self.body_indexes]
        q_anchor_inv = quat_conjugate(self.anchor_quat_w).unsqueeze(1).expand_as(q_body)
        q_rel = quat_apply(q_anchor_inv.reshape(-1, 4), q_body.reshape(-1, 4))
        return q_rel.reshape(self.total_dataset_size, -1)

    @property
    def body_lin_vel_b(self) -> torch.Tensor:
        v_body = self.body_lin_vel_w_all[:, self.body_indexes]
        v_anchor = self.anchor_lin_vel_w.unsqueeze(1).expand_as(v_body)
        anchor_quat = self.anchor_quat_w.unsqueeze(1).expand(v_body.shape[0], v_body.shape[1], 4)
        rel_local = quat_apply_inverse(anchor_quat.reshape(-1, 4), (v_body - v_anchor).reshape(-1, 3))
        return rel_local.reshape(self.total_dataset_size, -1)

    @property
    def body_ang_vel_b(self) -> torch.Tensor:
        w_body = self.body_ang_vel_w_all[:, self.body_indexes]
        w_anchor = self.anchor_ang_vel_w.unsqueeze(1).expand_as(w_body)
        anchor_quat = self.anchor_quat_w.unsqueeze(1).expand(w_body.shape[0], w_body.shape[1], 4)
        rel_local = quat_apply_inverse(anchor_quat.reshape(-1, 4), (w_body - w_anchor).reshape(-1, 3))
        return rel_local.reshape(self.total_dataset_size, -1)

    @property
    def base_lin_vel(self) -> torch.Tensor:
        return quat_apply_inverse(self.anchor_quat_w, self.anchor_lin_vel_w)

    @property
    def base_ang_vel(self) -> torch.Tensor:
        return quat_apply_inverse(self.anchor_quat_w, self.anchor_ang_vel_w)

    # ----------------------- Transition index builder -----------------------

    def observation_dim_cast(self, name: str) -> int:
        if hasattr(self, name):
            obs_term: torch.Tensor = getattr(self, name)
            assert isinstance(obs_term, torch.Tensor), f"invalid observation name: {name} for get dim"
            return obs_term.shape[-1]
        raise NotImplementedError(f"Failed for term: {name}")

    def init_observation_dims(self):
        observation_dims = [self.observation_dim_cast(t) for t in self.observation_terms]
        self.observation_dim = sum(observation_dims)
        self.observation_dims = observation_dims

    def _build_transition_indices(self, traj_lengths: List[int], device: str):
        idx_t = []
        idx_tp1 = []
        offset = 0
        for L in traj_lengths:
            if L >= 2:
                t = torch.arange(offset, offset + L - 1)
                idx_t.append(t)
                idx_tp1.append(t + 1)
            offset += L
        return torch.cat(idx_t).to(device), torch.cat(idx_tp1).to(device)

    # ----------------------- Batch Sampling API -----------------------

    def sample_batch(self, batch_size: int):
        if getattr(self.cfg, "balance_postures", False):
            idx = torch.multinomial(self._posture_sample_weights, batch_size, replacement=True)
        else:
            idx = torch.randint(0, len(self.index_t), (batch_size,), device=self.device)
        return self.index_t[idx], self.index_tp1[idx]

    def feed_forward_generator(self, num_mini_batch: int, mini_batch_size: int):
        for _ in range(num_mini_batch):
            t, tp1 = self.sample_batch(mini_batch_size)
            yield self.build_transition(t, tp1)

    def build_transition(self, t: torch.Tensor, tp1: torch.Tensor):
        res_t, res_tp1 = [], []
        for term in self.observation_terms:
            arr = getattr(self, term)
            res_t.append(arr[t])
            res_tp1.append(arr[tp1])
        return torch.cat(res_t, dim=-1), torch.cat(res_tp1, dim=-1)


@configclass
class MotionDatasetCfg:
    class_type: type[MotionDataset] = MotionDataset
    asset_name: str = "robot"
    motion_files: List[str] = MISSING
    body_names: List[str] = MISSING
    amp_obs_terms: List[str] = MISSING
    anchor_name: str = MISSING
    joint_names: List[str] | None = None
    balance_postures: bool = True
    num_postures: int = 3
