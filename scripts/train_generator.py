"""Train the 10Hz Scene-Conditioned Two-Stage Diffusion Motion Generator (Kimodo x MotionBricks).

Supports:
1. Training directly on paired `(3D multi-layer obstacle rays + goal + 4-frame history -> 10Hz root+body trajectory)`
   rollouts collected from `CHE-G1-Nav-Perceptive-v0` / `CHE-X2-Nav-Perceptive-v0` (`--rollout_npz`), OR
2. Bootstrapping from the multi-posture reference library paired with exact 3D obstacle raycasts
   (empty/pillar -> upright walk, low overhang -> crouch walk, narrow doorway -> tucked-arm sidestep).
"""

from __future__ import annotations

import argparse
import glob
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

CHE_ROOT = Path(__file__).resolve().parents[1]
CHE_LAB_SRC = CHE_ROOT / "source" / "che_lab"
if str(CHE_LAB_SRC) not in sys.path:
    sys.path.insert(0, str(CHE_LAB_SRC))

from che_lab.core.embodiment import (  # noqa: E402
    POSTURE_CROUCH,
    POSTURE_SIDESTEP,
    EmbodimentSpec,
    get_embodiment_spec,
)
from che_lab.core.generator_model import MotionGeneratorCfg, SceneConditionedMotionGenerator  # noqa: E402
from che_lab.core.mjcf_builder import build_navigation_scenario  # noqa: E402
from che_lab.core.obs_builder import quat_rotate_inverse_np  # noqa: E402
from che_lab.core.perception import obstacles_to_torch_tensors, raycast_boxes_torch  # noqa: E402


def build_paired_scene_motion_tensors(
    spec: EmbodimentSpec,
    cfg: MotionGeneratorCfg,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build paired `(cond_flat, target_traj_10hz)` tensors linking 3D obstacle rays to multi-posture motions."""
    folder = "g1" if spec.robot_name == "g1" else "x2_ultra"
    motion_files = sorted(glob.glob(str(CHE_ROOT / "data" / "motions" / folder / "*.npz")))
    if not motion_files:
        raise FileNotFoundError(f"No motion `.npz` found under data/motions/{folder}. Run build_multiposture_motions.py first.")

    scen_open = build_navigation_scenario("empty")
    scen_beam = build_navigation_scenario("low_overhang", beam_clearance=0.98)
    scen_gap = build_navigation_scenario("narrow_gap", gap_width=0.40)

    cond_list: list[np.ndarray] = []
    traj_list: list[np.ndarray] = []
    q0 = spec.default_active_pos
    stride = 5  # 50Hz -> 10Hz

    for mf in motion_files:
        d = np.load(mf, allow_pickle=False)
        q_act = d["joint_pos"][::stride, spec.active_indices_in_29]  # (T10, D)
        r_pos = d["root_pos_w"][::stride]                            # (T10, 3)
        r_quat = d["root_quat_w"][::stride]                          # (T10, 4)
        pid = int(d["posture_id"][0])
        T10 = q_act.shape[0]
        if T10 < cfg.history_frames + cfg.horizon + 1:
            continue

        q_rel = q_act - q0[None, :]
        # Select matching 3D obstacle geometry for raycasting
        if pid == POSTURE_CROUCH:
            scen = scen_beam
            approach_x_offset = 0.85  # Place robot 0.75m in front of x=1.6m overhang beam
            goal_heading = 0.0
        elif pid == POSTURE_SIDESTEP:
            scen = scen_gap
            approach_x_offset = 1.05
            # Turned -90 deg so left side faces +X doorway (or +90 deg for right sidestep)
            vy_sign = 1.0 if (r_pos[-1, 1] - r_pos[0, 1]) >= 0.0 else -1.0
            goal_heading = 0.5 * math.pi * vy_sign
        else:
            scen = scen_open
            approach_x_offset = 0.0
            goal_heading = 0.0

        box_c, box_h = obstacles_to_torch_tensors(scen.obstacles, num_envs=1, device="cpu")

        for t in range(cfg.history_frames - 1, T10 - cfg.horizon - 1):
            # 4-frame history `(4, 1 + D)`
            hist_idx = slice(t - cfg.history_frames + 1, t + 1)
            hist_feat = np.concatenate([r_pos[hist_idx, 2:3], q_rel[hist_idx]], axis=-1).reshape(-1)

            # Virtual robot pose in front of the matching 3D obstacle for realistic sensor rays
            virt_pos = torch.tensor([[approach_x_offset, 0.0, float(r_pos[t, 2])]], dtype=torch.float32)
            virt_quat = torch.tensor(r_quat[t : t + 1], dtype=torch.float32)
            rays_norm, _ = raycast_boxes_torch(
                virt_pos,
                virt_quat,
                box_c,
                box_h,
                sensor_height_above_pelvis=float(spec.sensor_offset_torso[2]),
                sensor_forward_offset=float(spec.sensor_offset_torso[0]),
            )
            goal_polar = np.array([0.45, math.cos(goal_heading), math.sin(goal_heading)], dtype=np.float32)
            cond = np.concatenate([hist_feat, goal_polar, rays_norm[0].numpy()], axis=0).astype(np.float32)

            # Future H=10 steps @ 10Hz: `(dx_b, dy_b, target_z, dyaw_b, q_rel)`
            fut_slice = slice(t + 1, t + 1 + cfg.horizon)
            prev_slice = slice(t, t + cfg.horizon)
            dp_w = r_pos[fut_slice] - r_pos[prev_slice]
            dp_b = quat_rotate_inverse_np(r_quat[prev_slice], dp_w)

            root_4d = np.zeros((cfg.horizon, 4), dtype=np.float32)
            root_4d[:, 0:2] = dp_b[:, 0:2]
            root_4d[:, 2] = r_pos[fut_slice, 2]
            root_4d[:, 3] = 0.0

            target_seq = np.concatenate([root_4d, q_rel[fut_slice]], axis=-1).astype(np.float32)
            cond_list.append(cond)
            traj_list.append(target_seq)

            # Augment obstacle-entry trigger: robot approaching from upright standing history sees low overhang / narrow gap!
            if pid in (POSTURE_CROUCH, POSTURE_SIDESTEP):
                up_pos = torch.tensor([[approach_x_offset, 0.0, float(spec.nominal_pelvis_z)]], dtype=torch.float32)
                up_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
                up_rays, _ = raycast_boxes_torch(
                    up_pos,
                    up_quat,
                    box_c,
                    box_h,
                    sensor_height_above_pelvis=float(spec.sensor_offset_torso[2]),
                    sensor_forward_offset=float(spec.sensor_offset_torso[0]),
                )
                up_hist_step = np.concatenate([[spec.nominal_pelvis_z], np.zeros(spec.num_actions, dtype=np.float32)])
                up_hist = np.tile(up_hist_step, cfg.history_frames)
                up_cond = np.concatenate([up_hist, goal_polar, up_rays[0].numpy()], axis=0).astype(np.float32)
                cond_list.append(up_cond)
                traj_list.append(target_seq)

    cond_tensor = torch.tensor(np.stack(cond_list, axis=0), dtype=torch.float32, device=device)
    traj_tensor = torch.tensor(np.stack(traj_list, axis=0), dtype=torch.float32, device=device)
    return cond_tensor, traj_tensor


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CHE 10Hz Scene-Conditioned Motion Generator.")
    parser.add_argument("--robot", type=str, default="g1", choices=["g1", "x2"])
    parser.add_argument("--dof_mode", type=int, default=29, choices=[29, 23])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--rollout_npz", type=Path, default=None, help="Optional IsaacLab rollout `.npz` dataset.")
    parser.add_argument("--out_ckpt", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    spec = get_embodiment_spec(args.robot, dof_mode=args.dof_mode)
    cfg = MotionGeneratorCfg()
    gen = SceneConditionedMotionGenerator(spec, cfg=cfg, device=args.device)

    if args.rollout_npz is not None and args.rollout_npz.is_file():
        raw = np.load(args.rollout_npz, allow_pickle=False)
        cond_t = torch.tensor(raw["cond"], dtype=torch.float32)
        traj_t = torch.tensor(raw["traj"], dtype=torch.float32)
    else:
        cond_t, traj_t = build_paired_scene_motion_tensors(spec, cfg, device="cpu")

    loader = DataLoader(TensorDataset(cond_t, traj_t), batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(gen.model.parameters(), lr=args.lr, weight_decay=1e-4)

    print(f"[CHE Generator] Training on {cond_t.shape[0]} windows | robot={spec.robot_name} ({spec.dof_mode}-DoF) | device={args.device}")
    gen.model.train()
    for ep in range(1, args.epochs + 1):
        ep_loss = 0.0
        steps = 0
        for b_cond, b_traj in loader:
            b_cond = b_cond.to(args.device)
            b_traj = b_traj.to(args.device)
            optimizer.zero_grad()
            loss = gen.compute_training_loss(b_traj, b_cond)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.model.parameters(), 1.0)
            optimizer.step()
            ep_loss += float(loss.item())
            steps += 1
        if ep == 1 or ep % 20 == 0 or ep == args.epochs:
            print(f"  Epoch {ep:03d}/{args.epochs:03d} | diffusion_loss = {ep_loss / max(steps, 1):.5f}")

    out_path = args.out_ckpt or (CHE_ROOT / "outputs" / "ckpts" / f"generator_{spec.robot_name}_{spec.dof_mode}dof.pt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gen.save(str(out_path))
    print(f"[CHE Generator] Saved trained checkpoint -> {out_path}")


if __name__ == "__main__":
    main()
