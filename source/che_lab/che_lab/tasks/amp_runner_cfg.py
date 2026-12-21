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


def _resolve_motion_files(robot_name: str, obs_mode: TaskObsMode, *, x2_posture_control=False) -> list[str]:
    if x2_posture_control:
        base_dir = CHE_ROOT / "data/motions/x2_ultra_v4"
        files = sorted(base_dir.glob("*.npz"))
        required = {"crouch_planted_38", "crouch_planted_42", "crouch_walk_40_15", "crouch_transition_40"}
        if len(files) != 38 or not required.issubset({p.stem for p in files}):
            raise FileNotFoundError(f"X2 Posture v1/v2 needs the complete 38-clip V4 bank at {base_dir}")
        return [str(p) for p in files]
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
    *,
    x2_posture_control: bool = False,
    x2_alignment: bool = False,
) -> AMPRunnerCfg:
    """Construct a complete `beyondAMP` `AMPRunnerCfg` tailored to the embodiment and navigation phase."""
    spec = get_embodiment_spec(robot_name, dof_mode=dof_mode)
    x2_walk = spec.robot_name == "x2" and obs_mode == "posture_5d"
    if x2_alignment and not x2_posture_control:
        raise ValueError("X2 alignment requires posture control")
    if x2_posture_control and not (x2_walk and dof_mode == 29):
        raise ValueError("X2 Posture v1/v2 requires X2 29-DoF posture_5d")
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
            motion_files=_resolve_motion_files(spec.robot_name, obs_mode, x2_posture_control=x2_posture_control),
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
    if x2_alignment:
        cfg.experiment_name = "che_x2_posture_v2_29dof"
        # Preserve the 50:50 task mix. Only well-aligned gait earns the extra style credit.
        cfg.amp_reward_coef = 2.4
    elif x2_posture_control:
        cfg.experiment_name = "che_x2_posture_v1_29dof"
    cfg.max_iterations = max_iterations
    return cfg


def build_nav_runner_cfg():
    cfg = build_che_amp_runner_cfg("x2", 29, "posture_5d", 2, x2_posture_control=True, x2_alignment=True)
    cfg.experiment_name = "che_x2_nav_gtrxl_v0"
    cfg.num_steps_per_env = 50
    cfg.empirical_normalization = False
    cfg.algorithm.learning_rate = 3.e-4
    cfg.algorithm.num_learning_epochs = 2
    cfg.algorithm.schedule = "fixed"
    cfg.algorithm.use_clipped_value_loss = False
    cfg.algorithm.class_name = "NavPPO"
    cfg.policy.class_name = "NavGTrXL"
    cfg.policy.init_noise_std = 0.082085
    cfg.policy.noise_std_type = "log"
    return cfg
