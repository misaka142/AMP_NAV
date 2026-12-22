"""Clean IsaacLab v2.3.0 + beyondAMP Training Entrypoint for CHE Multi-Posture Navigation.

Note: Keep this file pure (zero `trainreg` hooks or personal credentials hardcoded).
On the group Linux GPU server, launch externally inside `tmux` via:
    trainreg run -- python scripts/train_amp.py --task CHE-G1-Nav-Perceptive-v0 --num_envs 4096 --headless
"""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys

CHE_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("beyondAMP", "rsl_rl_amp", "che_lab"):
    _p = str(CHE_ROOT / "source" / _pkg)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from isaaclab.app import AppLauncher  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train CHE Humanoid Multi-Posture AMP / Perceptive Navigation Policy.")
    parser.add_argument("--task", type=str, default="CHE-G1-AMP-Vel-v0", help="Registered CHE Gym task ID.")
    parser.add_argument("--num_envs", type=int, help="Parallel environments (64 for head depth, otherwise 4096).")
    parser.add_argument("--estimated_state", action="store_true", help="IMU and encoder leg odometry, asymmetric PPO")
    parser.add_argument("--truth_steps", type=int, default=0, help="Training rollouts to anneal pose guidance to zero")
    parser.add_argument("--nav_save_interval", type=int, help="PPO checkpoint interval in iterations")
    parser.add_argument("--nav_stage", choices=("bc", "distill", "ppo", "eval"), default="bc")
    parser.add_argument("--end_to_end", action="store_true", help="Require a learned depth-to-joint student")
    parser.add_argument("--offset_beam", action="store_true", help="Use offset targets in the X2 beam course")
    parser.add_argument("--nav_expert", help="Mixed RobustStudent .pt used only to generate distillation targets")
    parser.add_argument("--nav_course", choices=("straight", "turn", "pillar", "beam", "door", "corridor", "mixed", "table"), default="straight")
    parser.add_argument("--dynamics", choices=("off", "wide", "grip"), default="off",
                        help="X2 Nav physics randomization with a default single velocity perturbation")
    parser.add_argument("--push_profile", default="default",
                         choices=("default", "warmup", "challenge", "lateral", "diagonal", "repeat", "adaptive"),
                        help="Replace the default push in end-to-end X2 beam PPO or evaluation")
    parser.add_argument("--sim2real", choices=("off", "field", "stress"), default="off")
    parser.add_argument("--door_thickness", type=float, help="Jamb depth in metres. Does not change policy inputs.")
    parser.add_argument("--nav_blind", action="store_true", help="Eval only: mask depth to test visual dependence")
    parser.add_argument("--nav_early_return", action="store_true",
                        help="Eval only: package the earlier post-exit steering profile as course.pt")
    parser.add_argument("--teacher_ckpt", help="Pinned X2 Posture-v2 2500 checkpoint")
    parser.add_argument("--nav_video", action="store_true", help="Record one environment at 10 Hz")
    parser.add_argument("--nav_video_env", type=int, default=0, help="Environment index for video and trace")
    parser.add_argument("--brake_at", type=float, default=.62, help="Teacher braking distance in meters")
    parser.add_argument("--max_iterations", type=int, default=None, help="Override max PPO+AMP training iterations.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--log_root", type=str, default=str(CHE_ROOT / "outputs" / "logs"), help="Output directory.")
    parser.add_argument("--resume_ckpt", type=str, default=None, help="Optional checkpoint `.pt` path to resume from.")
    parser.add_argument("--rldevice", type=str, default="cuda:0", help="PyTorch RL device.")
    AppLauncher.add_app_launcher_args(parser)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args_cli = parser.parse_args()
    navigation = args_cli.task == "CHE-X2-Nav-GTrXL-v0"
    if args_cli.num_envs is None:
        args_cli.num_envs = 64 if navigation else 4096
    if args_cli.num_envs < 1:
        parser.error("--num_envs must be positive")
    if args_cli.nav_stage == "distill":
        args_cli.end_to_end = True
        if not args_cli.nav_expert:
            parser.error("Use --nav_expert with a mixed RobustStudent .pt for distillation")
    elif args_cli.nav_expert:
        parser.error("--nav_expert is only used for distillation")
    if args_cli.end_to_end and (not navigation or args_cli.nav_stage == "bc" or args_cli.nav_early_return):
        parser.error("Use --end_to_end with X2 GTrXL distill, ppo or eval without legacy steering options")
    if args_cli.end_to_end and args_cli.nav_stage != "distill" and not args_cli.resume_ckpt:
        parser.error("Use --resume_ckpt with a distilled end-to-end student")
    if args_cli.dynamics != "off" and not navigation:
        parser.error("--dynamics requires X2 GTrXL navigation")
    if args_cli.push_profile != "default" and not (
            args_cli.end_to_end and args_cli.nav_course == "beam" and args_cli.nav_stage in ("ppo", "eval")):
        parser.error("Impact profiles require --end_to_end --nav_course beam and --nav_stage ppo or eval")
    if args_cli.offset_beam and (not args_cli.end_to_end or args_cli.nav_course != "beam"):
        parser.error("--offset_beam requires an end-to-end X2 beam run")
    if args_cli.push_profile == "adaptive":
        if not (args_cli.nav_stage == "ppo" and args_cli.estimated_state and not args_cli.truth_steps
                and args_cli.dynamics != "off" and args_cli.sim2real != "off" and args_cli.num_envs >= 10):
            parser.error("Adaptive beam PPO needs 10+ streams, estimated state, zero truth, physics and sensor noise")
        args_cli.offset_beam = True
    if args_cli.estimated_state and not (args_cli.end_to_end and args_cli.nav_stage in ("ppo", "eval")):
        parser.error("Estimated observations require end-to-end PPO or eval")
    if args_cli.truth_steps < 0 or (args_cli.truth_steps and not (
            args_cli.estimated_state and args_cli.nav_stage == "ppo")):
        parser.error("Truth annealing requires estimated-state PPO")
    if args_cli.nav_save_interval is not None and (
            not navigation or args_cli.nav_stage != "ppo" or args_cli.nav_save_interval < 1):
        parser.error("Use a positive --nav_save_interval for navigation PPO")
    if navigation and not args_cli.enable_cameras:
        parser.error("X2 GTrXL requires --enable_cameras")
    if navigation and args_cli.nav_stage == "bc" and args_cli.nav_course != "straight":
        parser.error("Distill the straight course first, then use PPO for steering")
    if args_cli.nav_blind and (not navigation or args_cli.nav_stage != "eval"):
        parser.error("Use --nav_blind only in navigation evaluation")
    if args_cli.nav_early_return and (not navigation or args_cli.nav_stage != "eval"):
        parser.error("Select the post-exit steering profile during navigation evaluation")
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    import gymnasium as gym
    import torch
    from isaaclab.utils.io import dump_yaml

    from beyondAMP.isaaclab.rsl_rl.amp_wrapper import AMPEnvWrapper
    from beyondAMP.isaaclab.rsl_rl.exporter import export_policy_as_jit, export_policy_as_onnx
    import che_lab.tasks as che_tasks
    from rsl_rl_amp.runners.amp_on_policy_runner import AMPOnPolicyRunner

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if args_cli.task not in che_tasks.TASK_REGISTRY_MAP:
        raise KeyError(f"Unknown task '{args_cli.task}'. Available: {list(che_tasks.TASK_REGISTRY_MAP)}")

    env_cfg_cls, runner_factory = che_tasks.TASK_REGISTRY_MAP[args_cli.task]
    env_cfg = env_cfg_cls()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed

    agent_cfg = runner_factory()
    if args_cli.end_to_end:
        agent_cfg.experiment_name = "che_x2_nav_e2e"
        agent_cfg.policy.class_name = "EndToEndStudent"
        if args_cli.resume_ckpt:
            prior = torch.load(args_cli.resume_ckpt, map_location="cpu", weights_only=True)
            if "scene.weight" in prior["model"]:
                agent_cfg.policy.class_name = "GoalVisualStudent"
            del prior
        elif args_cli.nav_course == "beam":
            agent_cfg.policy.class_name = "GoalVisualStudent"
        env_cfg.end_to_end = True
        env_cfg.estimated_state = args_cli.estimated_state
        env_cfg.truth_steps = args_cli.truth_steps
        env_cfg.distill = args_cli.nav_stage == "distill"
        env_cfg.offset_beam = args_cli.offset_beam
        env_cfg.resample_mixed = args_cli.nav_stage == "ppo" and args_cli.nav_course == "mixed"
        if args_cli.nav_stage == "distill" and args_cli.nav_course == "straight":
            agent_cfg.algorithm.learning_rate = 1.e-5
    if navigation and args_cli.nav_stage == "ppo":
        agent_cfg.algorithm.learning_rate = 1.e-5
        agent_cfg.policy.init_noise_std = .03
        if args_cli.nav_save_interval:
            agent_cfg.save_interval = args_cli.nav_save_interval
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.seed = args_cli.seed
    agent_cfg.device = args_cli.rldevice

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = os.path.join(args_cli.log_root, agent_cfg.experiment_name, timestamp)
    os.makedirs(log_dir, exist_ok=True)

    if navigation:
        from rsl_rl_amp.runners.nav_runner import run_navigation
        from che_lab.core.x2_beam import BEAM_SECONDS, LOOK_UP
        from che_lab.core.x2_table import TABLE_SECONDS
        from che_lab.core.x2_door import DOOR_SECONDS
        from che_lab.core.x2_corridor import CORRIDOR_SECONDS, MIXED_SECONDS
        from che_lab.core.x2_transfer import PROFILES
        env_cfg.sim2real = args_cli.sim2real
        env_cfg.dynamics = args_cli.dynamics
        env_cfg.push_profile = args_cli.push_profile
        if env_cfg.sim2real != "off":
            noise = PROFILES[env_cfg.sim2real]
            env_cfg.depth_delay = noise["delay"]
            env_cfg.depth_dropout, env_cfg.depth_holes = noise["dropout"], noise["holes"]
        env_cfg.brake_at = args_cli.brake_at
        env_cfg.course = args_cli.nav_course
        env_cfg.blind = args_cli.nav_blind
        durations = {"beam": BEAM_SECONDS, "door": DOOR_SECONDS, "corridor": CORRIDOR_SECONDS,
                     "mixed": MIXED_SECONDS, "table": TABLE_SECONDS}
        if env_cfg.course in durations:
            env_cfg.episode_length_s = durations[env_cfg.course]
            if env_cfg.course == "corridor":
                env_cfg.scene.env_spacing = 24.
            if env_cfg.course == "mixed":
                env_cfg.scene.env_spacing = 34.
            if args_cli.door_thickness is not None:
                env_cfg.door_thickness = args_cli.door_thickness
            env_cfg.head_pitch = LOOK_UP
        elif args_cli.resume_ckpt or args_cli.nav_expert:
            prior = torch.load(args_cli.resume_ckpt or args_cli.nav_expert, map_location="cpu", weights_only=True)
            env_cfg.head_pitch = prior["meta"].get("head_pitch", 0.)
            del prior
        env_cfg.robot_cfg.init_state.joint_pos["head_pitch_joint"] = env_cfg.head_pitch
        if args_cli.nav_video:
            env_cfg.viewer.origin_type = "env"
            env_cfg.viewer.env_index = args_cli.nav_video_env
            env_cfg.viewer.eye = (2., -4.8, 3.4)
            env_cfg.viewer.lookat = (2., 0., .65)
            if env_cfg.course == "door":
                env_cfg.viewer.eye = (6.8, -4.2, 6.4)
                env_cfg.viewer.lookat = (3., 0., .65)
            if env_cfg.course == "corridor":
                env_cfg.viewer.eye = (8., -6.2, 8.8)
                env_cfg.viewer.lookat = (6.5, 0., .6)
            if env_cfg.course == "mixed":
                env_cfg.viewer.eye = (10., -10., 13.)
                env_cfg.viewer.lookat = (10., 0., .6)
            env_cfg.viewer.resolution = (960, 544)
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.nav_video else None)
        try:
            dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
            dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
            print(f"[nav] {log_dir}", flush=True)
            run_navigation(env.unwrapped, agent_cfg, args_cli, log_dir)
        finally:
            env.close()
            simulation_app.close()
        return

    env = gym.make(args_cli.task, cfg=env_cfg)
    wrapped_env = AMPEnvWrapper(env, clip_actions=6.0, motion_dataset=agent_cfg.amp_data)

    runner = AMPOnPolicyRunner(wrapped_env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    if args_cli.resume_ckpt:
        print(f"[CHE Train] Resuming from checkpoint: {args_cli.resume_ckpt}")
        runner.load(args_cli.resume_ckpt)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # Auto-export deployment-ready JIT & ONNX policies on completion
    export_dir = os.path.join(log_dir, "exported")
    normalizer = getattr(runner, "obs_normalizer", None)
    export_policy_as_jit(runner.alg.actor_critic, normalizer, path=export_dir, filename="policy_jit.pt")
    try:
        export_policy_as_onnx(runner.alg.actor_critic, normalizer=normalizer, path=export_dir, filename="policy.onnx")
    except Exception as exc:
        print(f"[WARN] Optional ONNX export skipped during shutdown ({exc}); use scripts/export_onnx.py offline.")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
