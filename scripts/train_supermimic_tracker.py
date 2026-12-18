"""Clean IsaacLab v2.3.0 SuperMimic 50Hz Universal Whole-Body Tracker Training Entrypoint.

Trains the pure-proprioceptive 71-D SE(2) World Model, clipped Twin Critic, and upper/lower-body
decoupled 50Hz Universal Tracker (`10 + 4*D -> D`) via 32-step differentiable imagination BPTT.
Exports deployment-ready `exported/policy_jit.pt`, optional `exported/policy.onnx`, and `exported/deploy_meta.json`.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys
import time

CHE_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("beyondAMP", "rsl_rl_amp", "che_lab"):
    _p = str(CHE_ROOT / "source" / _pkg)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from isaaclab.app import AppLauncher  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train CHE Pure-Proprioceptive SuperMimic 50Hz Universal Whole-Body Tracker."
    )
    parser.add_argument(
        "--task",
        type=str,
        default="CHE-G1-AMP-Tracker-v0",
        help="Registered CHE Universal Tracker task ID (e.g. CHE-G1-AMP-Tracker-v0 or CHE-X2-AMP-Tracker-v0).",
    )
    parser.add_argument("--num_envs", type=int, default=4096, help="Number of parallel IsaacLab environments.")
    parser.add_argument("--max_iterations", type=int, default=3000, help="Total SuperMimic training iterations.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--compile", action="store_true", help="Enable PyTorch 2.7 torch.compile for WM & BPTT.")
    parser.add_argument("--log_root", type=str, default=str(CHE_ROOT / "outputs" / "logs"), help="Log output root.")
    parser.add_argument("--motions_dir", type=str, default=None, help="Optional override directory of 50Hz .npz motions.")
    parser.add_argument("--resume_ckpt", type=str, default=None, help="Optional checkpoint `.pt` path to resume from.")
    parser.add_argument("--save_interval", type=int, default=200, help="Checkpoint & export interval in iterations.")
    parser.add_argument("--rldevice", type=str, default="cuda:0", help="PyTorch training device.")
    AppLauncher.add_app_launcher_args(parser)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args_cli = parser.parse_args()

    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    import gymnasium as gym
    import torch

    from che_lab.supermimic import (
        DifferentiableMjTreeKinematics,
        MultiPostureMotionBank,
        SuperMimicTrackerCfg,
        SuperMimicTrackerTrainer,
    )
    import che_lab.tasks as che_tasks

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args_cli.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args_cli.seed)

    if args_cli.task not in che_tasks.TASK_REGISTRY_MAP:
        raise KeyError(f"Unknown task '{args_cli.task}'. Available: {list(che_tasks.TASK_REGISTRY_MAP)}")

    env_cfg_cls, _ = che_tasks.TASK_REGISTRY_MAP[args_cli.task]
    env_cfg = env_cfg_cls()
    if env_cfg.obs_mode != "universal_tracker":
        raise ValueError(
            f"Task '{args_cli.task}' has obs_mode='{env_cfg.obs_mode}'; expected 'universal_tracker'."
        )
    env_cfg.scene.num_envs = int(args_cli.num_envs)
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = int(args_cli.seed)

    rl_device = torch.device(args_cli.rldevice)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    exp_name = f"che_sm_tracker_{env_cfg.robot_name}_{env_cfg.dof_mode}dof"
    log_dir = Path(args_cli.log_root) / exp_name / timestamp
    log_dir.mkdir(parents=True, exist_ok=True)
    export_dir = log_dir / "exported"

    env = gym.make(args_cli.task, cfg=env_cfg)
    unwrapped = env.unwrapped
    spec = unwrapped.robot_spec
    num_envs = int(unwrapped.num_envs)

    fk = DifferentiableMjTreeKinematics(spec.robot_name, dof_mode=spec.dof_mode, device=rl_device)
    motion_bank = MultiPostureMotionBank(fk, motions_dir=args_cli.motions_dir, dt=0.02, device=rl_device)
    cfg = SuperMimicTrackerCfg(
        compile_models=bool(args_cli.compile),
        save_interval=int(args_cli.save_interval),
    )
    trainer = SuperMimicTrackerTrainer(
        spec=spec,
        fk=fk,
        motion_bank=motion_bank,
        num_envs=num_envs,
        cfg=cfg,
        device=rl_device,
    )

    start_iter = 0
    if args_cli.resume_ckpt:
        start_iter = trainer.load_checkpoint(args_cli.resume_ckpt)
        print(f"[CHE SuperMimic] Resumed from '{args_cli.resume_ckpt}' at iteration {start_iter}", flush=True)

    # Initial posture-balanced RSI reset across all parallel environments
    env.reset()
    all_ids = torch.arange(num_envs, dtype=torch.long, device=rl_device)
    m_ids, t_steps, r_pose, r_vel, j_pos, j_vel, _ = motion_bank.sample_rsi_frames(
        num_envs, min_remaining=cfg.imagination_horizon + 2
    )
    unwrapped.reset_to_reference_frames(all_ids, r_pose, r_vel, j_pos, j_vel)

    s_cur = unwrapped.export_71d_robot_state().to(rl_device)
    prev_action = torch.zeros((num_envs, spec.num_actions), dtype=torch.float32, device=rl_device)
    ep_ids = torch.arange(num_envs, dtype=torch.int64, device=rl_device)
    next_ep_counter = num_envs

    T_roll = int(cfg.steps_per_env)
    critic_in_dim = trainer.critic.in_dim

    for it in range(start_iter, int(args_cli.max_iterations)):
        t0 = time.perf_counter()
        crit_in_buf = torch.empty((T_roll, num_envs, critic_in_dim), dtype=torch.float32, device=rl_device)
        rew_buf = torch.empty((T_roll, num_envs), dtype=torch.float32, device=rl_device)
        val_buf = torch.empty((T_roll, num_envs), dtype=torch.float32, device=rl_device)
        term_buf = torch.empty((T_roll, num_envs), dtype=torch.bool, device=rl_device)

        # 1. Collect `steps_per_env` real IsaacLab physics steps with mixed 25% det / 75% annealed explore
        with torch.no_grad():
            for t in range(T_roll):
                ref_t = motion_bank.get_reference_batch(m_ids, t_steps)
                obs_t = trainer.build_tracker_obs(s_cur, prev_action, ref_t)
                crit_in_t = trainer.build_critic_input(s_cur, ref_t)
                crit_in_buf[t].copy_(crit_in_t)
                val_buf[t].copy_(trainer.critic(crit_in_t, pessimistic=False))

                act_t = trainer.select_collect_actions(obs_t, it, int(args_cli.max_iterations), update_rms=True)
                _, _, terminated, truncated, _ = env.step(act_t.to(unwrapped.device))
                s_next_raw = unwrapped.export_71d_robot_state().to(rl_device)

                term_b = terminated.to(rl_device).bool()
                trunc_b = truncated.to(rl_device).bool()
                sim_done = term_b | trunc_b
                valid_step = ~sim_done

                # Update WM online normalizers strictly on unbroken physical transitions
                if bool(valid_step.any()):
                    trainer.world_model.update_normalizers(s_cur[valid_step], s_next_raw[valid_step])

                step_rew, _ = trainer.compute_step_reward_and_term(s_next_raw, ref_t, act_t, prev_action)
                step_rew = torch.where(valid_step, step_rew, torch.zeros_like(step_rew))
                rew_buf[t].copy_(step_rew)
                term_buf[t].copy_(term_b)

                next_t = t_steps + 1
                clip_end = next_t >= motion_bank.clip_lengths[m_ids]
                any_done = sim_done | clip_end

                trainer.replay.add(
                    state=s_cur,
                    action=act_t,
                    prev_action=prev_action,
                    next_state=s_next_raw,
                    motion_id=m_ids,
                    time_step=t_steps,
                    ep_id=ep_ids,
                    done=any_done,
                    valid=valid_step,
                )

                t_steps = next_t
                prev_action = act_t
                s_cur = s_next_raw

                if bool(any_done.any()):
                    reset_ids = any_done.nonzero(as_tuple=False).squeeze(-1)
                    n_res = int(reset_ids.numel())
                    rm, rt, rp, rv, rj, rjd, _ = motion_bank.sample_rsi_frames(
                        n_res, min_remaining=cfg.imagination_horizon + 2
                    )
                    unwrapped.reset_to_reference_frames(reset_ids, rp, rv, rj, rjd)
                    m_ids[reset_ids] = rm
                    t_steps[reset_ids] = rt
                    prev_action[reset_ids] = 0.0
                    ep_ids[reset_ids] = torch.arange(
                        next_ep_counter, next_ep_counter + n_res, dtype=torch.int64, device=rl_device
                    )
                    next_ep_counter += n_res
                    s_cur = unwrapped.export_71d_robot_state().to(rl_device)

            # Compute GAE(gamma, lambda) value targets for Critic
            last_ref = motion_bank.get_reference_batch(m_ids, t_steps)
            last_val = trainer.critic(trainer.build_critic_input(s_cur, last_ref), pessimistic=False)
            adv_buf = torch.zeros_like(rew_buf)
            gae = torch.zeros((num_envs,), dtype=torch.float32, device=rl_device)
            for t in reversed(range(T_roll)):
                not_term = (~term_buf[t]).float()
                v_next = last_val if t == T_roll - 1 else val_buf[t + 1]
                td_err = rew_buf[t] + cfg.gamma * v_next * not_term - val_buf[t]
                gae = td_err + cfg.gamma * cfg.lam * not_term * gae
                adv_buf[t] = gae
            ret_buf = adv_buf + val_buf

        # 2. Update World Model (8-step autoregressive) & Twin Critic
        wm_stats = trainer.update_world_model()
        crit_stats = trainer.update_critic(
            crit_in_buf.reshape(T_roll * num_envs, critic_in_dim),
            ret_buf.reshape(T_roll * num_envs),
        )

        # 3. Update Policy via 32-step differentiable imagination BPTT after WM warmup
        pol_stats: dict[str, float] = {}
        if it >= cfg.wm_warmup_iters:
            pol_stats = trainer.update_policy_bptt()

        elapsed = time.perf_counter() - t0
        if it % 10 == 0 or it == int(args_cli.max_iterations) - 1:
            sim_r = float(rew_buf.mean().item())
            wm_l = wm_stats.get("wm/loss", 0.0)
            wm_mm = wm_stats.get("wm/pos_err_mm", 0.0)
            cr_l = crit_stats.get("critic/loss", 0.0)
            im_r = pol_stats.get("policy/imag_return", 0.0)
            pt_m = pol_stats.get("policy/mean_p_term", 0.0)
            print(
                f"[Iter {it:04d}/{args_cli.max_iterations}] "
                f"sim_r={sim_r:.4f} | wm_loss={wm_l:.4f} ({wm_mm:.1f}mm) | "
                f"crit_loss={cr_l:.4f} | imag_ret={im_r:.3f} | p_term={pt_m:.4f} | {elapsed:.2f}s",
                flush=True,
            )

        if (it + 1) % cfg.save_interval == 0:
            trainer.save_checkpoint(log_dir / f"model_{it + 1:04d}.pt", iteration=it + 1)
            trainer.export_policy(export_dir, use_ema=True)

    # Final save & deployment bundle export
    trainer.save_checkpoint(log_dir / "model_final.pt", iteration=int(args_cli.max_iterations))
    exported = trainer.export_policy(export_dir, use_ema=True)
    for k, v in exported.items():
        print(f"[CHE SuperMimic Export {k:<6s}] -> {v}", flush=True)

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
