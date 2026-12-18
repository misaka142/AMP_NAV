"""Collect Successful 3D Multi-Posture Obstacle-Avoidance Rollouts in IsaacLab for Phase 3 Generator Training.

Pure script (zero `trainreg` hooks hardcoded). Run on the group Linux GPU server via:
    trainreg run -- python scripts/collect_nav_rollouts.py --task CHE-G1-Nav-Perceptive-v0 --ckpt <model.pt> --headless
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

CHE_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("beyondAMP", "rsl_rl_amp", "che_lab"):
    _p = str(CHE_ROOT / "source" / _pkg)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from isaaclab.app import AppLauncher  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect successful multi-posture navigation rollouts for Generator.")
    parser.add_argument("--task", type=str, default="CHE-G1-Nav-Perceptive-v0")
    parser.add_argument("--ckpt", type=str, required=True, help="Trained Phase-2 policy checkpoint `.pt`.")
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--rollout_steps_50hz", type=int, default=600)
    parser.add_argument("--out_npz", type=str, default=str(CHE_ROOT / "data" / "rollouts_nav_10hz.npz"))
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    import gymnasium as gym
    import numpy as np
    import torch

    from beyondAMP.isaaclab.rsl_rl.amp_wrapper import AMPEnvWrapper
    from che_lab.core.generator_model import MotionGeneratorCfg
    from che_lab.core.obs_builder import quat_rotate_inverse_np
    import che_lab.tasks as che_tasks
    from rsl_rl_amp.runners.amp_on_policy_runner import AMPOnPolicyRunner

    env_cfg_cls, runner_factory = che_tasks.TASK_REGISTRY_MAP[args.task]
    env_cfg = env_cfg_cls()
    env_cfg.scene.num_envs = args.num_envs
    agent_cfg = runner_factory()

    env = gym.make(args.task, cfg=env_cfg)
    wrapped = AMPEnvWrapper(env, clip_actions=6.0, motion_dataset=agent_cfg.amp_data)
    runner = AMPOnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(args.ckpt, load_optimizer=False)
    policy = runner.get_inference_policy(device=args.device)

    u_env = env.unwrapped
    spec = u_env.robot_spec
    q0 = spec.default_active_pos
    obs = wrapped.get_observations()

    pos_buf, quat_buf, qrel_buf, goal_buf, ray_buf, done_buf = [], [], [], [], [], []
    with torch.inference_mode():
        for step in range(args.rollout_steps_50hz):
            act = policy(obs)
            obs, _, _, dones, _, _, _ = wrapped.step(act, not_amp=False)
            if step % 5 == 0:  # Subsample 50Hz -> 10Hz
                D = spec.num_actions
                pos_buf.append(u_env.robot.data.root_pos_w.cpu().numpy())
                quat_buf.append(u_env.robot.data.root_quat_w.cpu().numpy())
                q_act = u_env.robot.data.joint_pos[:, u_env.active_joint_ids].cpu().numpy()
                qrel_buf.append(q_act - q0[None, :])
                obs_np = obs.cpu().numpy()
                goal_buf.append(obs_np[:, 7:10])
                ray_buf.append(obs_np[:, 10 + 3 * D :])
                done_buf.append(dones.cpu().numpy())

    pos_arr = np.stack(pos_buf, axis=0)    # (T10, N, 3)
    quat_arr = np.stack(quat_buf, axis=0)  # (T10, N, 4)
    qrel_arr = np.stack(qrel_buf, axis=0)  # (T10, N, D)
    goal_arr = np.stack(goal_buf, axis=0)  # (T10, N, 3)
    ray_arr = np.stack(ray_buf, axis=0)    # (T10, N, 105)
    done_arr = np.stack(done_buf, axis=0)  # (T10, N)

    gcfg = MotionGeneratorCfg()
    T10, N, _ = pos_arr.shape
    cond_list, traj_list = [], []
    for n in range(N):
        for t in range(gcfg.history_frames - 1, T10 - gcfg.horizon - 1):
            win_done = done_arr[t - gcfg.history_frames + 1 : t + 1 + gcfg.horizon, n]
            if np.any(win_done > 0):
                continue
            h_sl = slice(t - gcfg.history_frames + 1, t + 1)
            hist_feat = np.concatenate([pos_arr[h_sl, n, 2:3], qrel_arr[h_sl, n]], axis=-1).reshape(-1)
            cond = np.concatenate([hist_feat, goal_arr[t, n], ray_arr[t, n]], axis=0).astype(np.float32)

            f_sl = slice(t + 1, t + 1 + gcfg.horizon)
            p_sl = slice(t, t + gcfg.horizon)
            dp_b = quat_rotate_inverse_np(quat_arr[p_sl, n], pos_arr[f_sl, n] - pos_arr[p_sl, n])
            r4 = np.zeros((gcfg.horizon, 4), dtype=np.float32)
            r4[:, 0:2] = dp_b[:, 0:2]
            r4[:, 2] = pos_arr[f_sl, n, 2]
            traj = np.concatenate([r4, qrel_arr[f_sl, n]], axis=-1).astype(np.float32)
            cond_list.append(cond)
            traj_list.append(traj)

    out_path = Path(args.out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        cond=np.stack(cond_list, axis=0),
        traj=np.stack(traj_list, axis=0),
    )
    print(f"[CHE Rollout] Saved {len(cond_list)} collision-free 10Hz windows -> {out_path}")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
