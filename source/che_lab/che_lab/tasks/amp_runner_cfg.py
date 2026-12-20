"""`beyondAMP` Runner Configurations for All CHE Tasks (Unitree G1 & AgiBot Lingxi X2)."""

from __future__ import annotations

import glob

from isaaclab.utils import configclass

from beyondAMP.isaaclab.rsl_rl.configs.amp_cfg import AMPPPOAlgorithmCfg, AMPRunnerCfg
from beyondAMP.isaaclab.rsl_rl.configs.rl_cfg import RslRlPpoActorCriticCfg
from beyondAMP.motion.motion_dataset import MotionDataset, MotionDatasetCfg
from che_lab.core.x2_amp import X2MotionDataset, X2_TERMS
from che_lab.core.embodiment import CHE_ROOT, get_embodiment_spec
from che_lab.core.obs_builder import TaskObsMode

BASE_AMP_TERMS = [
    "joint_pos_rel",
    "joint_vel_rel",
    "base_lin_vel",
    "base_ang_vel",
    "anchor_height",
    "projected_gravity",
]

CONDITIONED_AMP_TERMS = BASE_AMP_TERMS + ["posture_onehot"]


def _resolve_motion_files(robot_name: str, obs_mode: TaskObsMode) -> list[str]:
    folder = "g1" if robot_name == "g1" else "x2_ultra"
    base_dir = CHE_ROOT / "data" / "motions" / folder
    if obs_mode == "vel_3d":
        files = sorted(glob.glob(str(base_dir / "upright_*.npz")))
    else:
        files = sorted(glob.glob(str(base_dir / "*.npz")))
    return files


def build_che_amp_runner_cfg(
    robot_name: str = "g1",
    dof_mode: int = 29,
    obs_mode: TaskObsMode = "vel_3d",
    max_iterations: int = 4000,
) -> AMPRunnerCfg:
    """Construct a complete `beyondAMP` `AMPRunnerCfg` tailored to the embodiment and navigation phase."""
    spec = get_embodiment_spec(robot_name, dof_mode=dof_mode)
    x2_walk = spec.robot_name == "x2" and obs_mode == "posture_5d"
    terms = CONDITIONED_AMP_TERMS if obs_mode == "posture_5d" else BASE_AMP_TERMS
    hidden = [512, 256, 128] if obs_mode in ("perceptive_nav", "universal_tracker") else [256, 256, 128]

    @configclass
    class DynamicCHEAMPRunnerCfg(AMPRunnerCfg):
        num_steps_per_env = 24
        save_interval = 200
        experiment_name = f"che_{spec.robot_name}_{obs_mode}_{dof_mode}dof"
        run_name = "beyond_amp"
        empirical_normalization = True
        policy = RslRlPpoActorCriticCfg(
            init_noise_std=0.8,
            actor_hidden_dims=hidden,
            critic_hidden_dims=hidden,
            activation="elu",
        )
        algorithm = AMPPPOAlgorithmCfg(
            class_name="AMPPPO",
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.005,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
            amp_replay_buffer_size=120000,
        )
        amp_data = MotionDatasetCfg(
            class_type=X2MotionDataset if x2_walk else MotionDataset,
            motion_files=_resolve_motion_files(spec.robot_name, obs_mode),
            body_names=list(spec.foot_body_names if x2_walk else spec.key_body_names),
            amp_obs_terms=X2_TERMS if x2_walk else terms,
            anchor_name=spec.pelvis_body_name,
            joint_names=list(spec.active_joint_names),
            balance_postures=(obs_mode != "vel_3d"),
            num_postures=3,
        )
        amp_discr_hidden_dims = [256, 256]
        # For X2 the style score is multiplied by measured locomotion evidence.
        amp_reward_coef = 2.0 if x2_walk else 0.5
        amp_task_reward_lerp = 0.50 if x2_walk else (0.65 if obs_mode == "perceptive_nav" else 0.55)
        amp_min_normalized_std = 0.02

    cfg = DynamicCHEAMPRunnerCfg()
    cfg.max_iterations = max_iterations
    return cfg
