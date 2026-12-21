"""Unified GPU-Vectorized IsaacLab v2.3.0 DirectRL Environment for CHE Multi-Posture Navigation.

Supports all 4 project phases on both Unitree G1 and AgiBot Lingxi X2 (29-DoF or 23-DoF):
1. `vel_3d` (Criterion 1): Upright velocity tracking `(vx, vy, wz)` + AMP style prior.
2. `posture_5d` (Criterion 2A): 5D primitive tracking `(vx, vy, wz, target_z, posture_id)` + Posture-Conditioned AMP.
3. `perceptive_nav` (Criterion 2B): Point-to-point navigation through randomized 3D narrow gaps (`0.36~0.48 m`),
   suspended low overhangs (`0.95~1.18 m`), and pillars using the 105-ray 3D multi-layer range sensor + Multi-Posture AMP.
4. `universal_tracker` (Phase 3): 50Hz whole-body motion tracker following 10Hz Generator root & joint targets.
"""

from __future__ import annotations

import glob
import math
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
import torch

from che_lab.core.embodiment import (
    CANONICAL_29DOF_JOINTS,
    CHE_ROOT,
    POSTURE_CROUCH,
    POSTURE_SIDESTEP,
    POSTURE_UPRIGHT,
    get_embodiment_spec,
)
from che_lab.core.obs_builder import TaskObsMode, build_obs_torch, get_policy_obs_dim, quat_rotate_inverse_torch
from che_lab.core.perception import DEFAULT_RAY_CFG, quat_wxyz_to_yaw_torch, raycast_boxes_torch
from che_lab.core.walking_reward import WalkingReward
from che_lab.core.x2_amp import X2MotionDataset, foot_features
from che_lab.core.x2_posture import (
    Alignment, CommandState, SquatSchedule, limit_twist_roll, posture_terms, reference_commands, waist_target,
)
from .robots_cfg import build_isaaclab_robot_cfg


@configclass
class CHENavigationEnvCfg(DirectRLEnvCfg):
    """Base configuration for CHE multi-posture humanoid navigation & tracking tasks."""

    robot_name: str = "g1"
    dof_mode: int = 29
    obs_mode: TaskObsMode = "vel_3d"

    decimation: int = 4
    episode_length_s: float = 16.0
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(dt=0.005, render_interval=4)

    action_space: int = 29
    observation_space: int = 96
    state_space: int = 105  # asymmetric critic privileged observation dim

    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=6.0, replicate_physics=True)
    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )
    robot_cfg: ArticulationCfg = build_isaaclab_robot_cfg("g1", 29)
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*", history_length=3, track_air_time=True
    )

    # Domain randomization & sensor noise for Sim-to-Sim / Sim-to-Real robustness
    ray_noise_std: float = 0.015
    ray_dropout_prob: float = 0.03
    action_rate_penalty: float = 0.01
    torque_penalty: float = 2.0e-6
    x2_reference_start_probability: float = .30
    x2_posture_control: bool = False
    x2_alignment: bool = False

    def __post_init__(self):
        spec = get_embodiment_spec(self.robot_name, self.dof_mode)
        self.action_space = spec.num_actions
        p_dim = get_policy_obs_dim(spec, self.obs_mode, height_error=self.x2_posture_control,
                                   heading_error=self.x2_alignment)
        if self.x2_alignment and not self.x2_posture_control:
            raise ValueError("X2 alignment requires posture control")
        if self.x2_posture_control:
            if (spec.robot_name, self.dof_mode, self.obs_mode) != ("x2", 29, "posture_5d"):
                raise ValueError("X2 posture control requires X2 29-DoF posture_5d")
        self.observation_space = p_dim
        # Critic receives policy_obs + true 3D base linear velocity + 6D obstacle clearance summary
        self.state_space = p_dim + 9
        self.robot_cfg = build_isaaclab_robot_cfg(self.robot_name, self.dof_mode).replace(
            prim_path="/World/envs/env_.*/Robot"
        )


class CHENavigationDirectEnv(DirectRLEnv):
    """GPU-vectorized DirectRLEnv compatible with `beyondAMP` `AMPEnvWrapper` and `AMPOnPolicyRunner`."""

    cfg: CHENavigationEnvCfg

    def __init__(self, cfg: CHENavigationEnvCfg, render_mode: str | None = None, **kwargs):
        self.robot_spec = get_embodiment_spec(cfg.robot_name, cfg.dof_mode)
        super().__init__(cfg, render_mode, **kwargs)

        # Map canonical 29-DoF & active DoF indices into IsaacLab Articulation's BFS joint ordering
        can_ids, _ = self.robot.find_joints(list(CANONICAL_29DOF_JOINTS), preserve_order=True)
        act_ids, _ = self.robot.find_joints(list(self.robot_spec.active_joint_names), preserve_order=True)
        self.canonical_joint_ids = torch.tensor(can_ids, dtype=torch.long, device=self.device)
        self.active_joint_ids = torch.tensor(act_ids, dtype=torch.long, device=self.device)

        all_j_ids = set(range(self.robot.num_joints))
        locked_ids = sorted(all_j_ids - set(act_ids))
        self.locked_joint_ids = torch.tensor(locked_ids, dtype=torch.long, device=self.device)

        self.default_all_jpos = self.robot.data.default_joint_pos.clone()
        self.active_action_scale = torch.tensor(
            self.robot_spec.active_action_scale, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        # Body indices for 3D obstacle SDF clearance & AMP observations
        torso_ids, _ = self.robot.find_bodies([self.robot_spec.anchor_body_name], preserve_order=True)
        self.torso_body_id = int(torso_ids[0])
        foot_ids, _ = self.robot.find_bodies(list(self.robot_spec.foot_body_names), preserve_order=True)
        self.foot_body_ids = torch.tensor(foot_ids, dtype=torch.long, device=self.device)
        self.walking = None
        self.squat_schedule = None
        self.command_state = None
        if self.robot_spec.robot_name == "x2" and cfg.obs_mode == "posture_5d":
            # ContactSensor and Articulation have independent body orderings.
            sensor_ids, _ = self.contact_sensor.find_bodies(list(self.robot_spec.foot_body_names), preserve_order=True)
            self.foot_sensor_ids = torch.tensor(sensor_ids, dtype=torch.long, device=self.device)
            self.walking = WalkingReward(self.num_envs, self.device, self.step_dt)
            if cfg.x2_posture_control:
                self.squat_schedule = SquatSchedule(self.num_envs, self.device, self.step_dt, aligned=cfg.x2_alignment)
                self.waist_index = self.robot_spec.active_joint_names.index("waist_pitch_joint")
                self.waist_request = torch.zeros(self.num_envs, device=self.device)
                if cfg.x2_alignment:
                    self.command_state = CommandState(self.num_envs, self.device, self.step_dt)
                    self.waist_excess = torch.zeros_like(self.waist_request)
        key_ids, _ = self.robot.find_bodies(list(self.robot_spec.key_body_names), preserve_order=True)
        self.key_body_ids = torch.tensor(key_ids, dtype=torch.long, device=self.device)

        # Buffers
        D = self.robot_spec.num_actions
        self.actions = torch.zeros((self.num_envs, D), dtype=torch.float32, device=self.device)
        self.prev_actions = torch.zeros((self.num_envs, D), dtype=torch.float32, device=self.device)

        # Commands: (vx, vy, wz, target_pelvis_z, posture_id)
        self.commands_5d = torch.zeros((self.num_envs, 5), dtype=torch.float32, device=self.device)
        self.commands_5d[:, 3] = self.robot_spec.nominal_pelvis_z
        self.goal_xy_w = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        self.prev_goal_dist = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)

        # Procedural per-env 3D obstacle boxes (M = 4 boxes per env: overhang beam, left/right narrow gap walls, pillar)
        self.num_obs_boxes = 4
        self.obs_centers_w = torch.zeros((self.num_envs, self.num_obs_boxes, 3), dtype=torch.float32, device=self.device)
        self.obs_halves = torch.full((self.num_envs, self.num_obs_boxes, 3), 0.01, dtype=torch.float32, device=self.device)
        self.obs_valid = torch.zeros((self.num_envs, self.num_obs_boxes), dtype=torch.bool, device=self.device)
        self.obstacle_hit_buf = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)

        # Reference motion bank for `universal_tracker` mode
        self._tracker_ref_q = None
        self._tracker_ref_z = None
        self._tracker_ref_vel_b = None
        self._tracker_phase_idx = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        if self.cfg.obs_mode == "universal_tracker":
            self._load_tracker_reference_bank()

    def _load_tracker_reference_bank(self) -> None:
        import numpy as np

        folder = "g1" if self.robot_spec.robot_name == "g1" else "x2_ultra"
        files = sorted(glob.glob(str(CHE_ROOT / "data" / "motions" / folder / "*.npz")))
        q_list, z_list, vb_list = [], [], []
        for f in files:
            d = np.load(f, allow_pickle=False)
            jp = d["joint_pos"][:, self.robot_spec.active_indices_in_29]
            rz = d["root_pos_w"][:, 2]
            rq = torch.tensor(d["root_quat_w"], dtype=torch.float32)
            rv_w = torch.tensor(np.gradient(d["root_pos_w"], 0.02, axis=0), dtype=torch.float32)
            rv_b = quat_rotate_inverse_torch(rq, rv_w)
            q_list.append(torch.tensor(jp, dtype=torch.float32))
            z_list.append(torch.tensor(rz, dtype=torch.float32))
            vb_list.append(rv_b)
        if q_list:
            self._tracker_ref_q = torch.cat(q_list, dim=0).to(self.device)
            self._tracker_ref_z = torch.cat(z_list, dim=0).to(self.device)
            self._tracker_ref_vel_b = torch.cat(vb_list, dim=0).to(self.device)

    def _setup_scene(self) -> None:
        self.robot = Articulation(self.cfg.robot_cfg)
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.contact_sensor = ContactSensor(self.cfg.contact_sensor)

        self.scene.articulations["robot"] = self.robot
        self.scene.sensors["contact_forces"] = self.contact_sensor
        self._setup_task_sensors()
        self.scene.clone_environments(copy_from_source=False)

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.78, 0.78, 0.80))
        light_cfg.func("/World/Light", light_cfg)

    def _setup_task_sensors(self) -> None:
        """Attach additional sensors to the source robot before scene replication."""

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.prev_actions.copy_(self.actions)
        self.actions = actions.clamp(-6.0, 6.0)
        if self.squat_schedule is not None:
            # X2 waist pitch has zero default. Keep the request for the overdrive cost.
            k = self.waist_index
            self.waist_request = self.actions[:, k] * self.active_action_scale[0, k]
            self.actions[:, k] = waist_target(self.waist_request) / self.active_action_scale[0, k]
            if self.command_state is not None:
                # Canonical X2 29-DoF yaw and roll have zero default position.
                scale = self.active_action_scale[:, 12:14]
                targets, self.waist_excess = limit_twist_roll(self.actions[:, 12:14] * scale)
                self.actions[:, 12:14] = targets / scale

    def _apply_action(self) -> None:
        q_target = self.default_all_jpos.clone()
        q_target[:, self.active_joint_ids] = (
            self.default_all_jpos[:, self.active_joint_ids] + self.actions * self.active_action_scale
        )
        self.robot.set_joint_position_target(q_target)

    def _compute_3d_obstacle_min_sdf(self) -> torch.Tensor:
        """Signed distance (m) from robot head, shoulders, elbows, torso & pelvis spheres to per-env 3D obstacle boxes."""
        if self.cfg.obs_mode != "perceptive_nav":
            return torch.full((self.num_envs,), 2.0, dtype=torch.float32, device=self.device)

        torso_pos = self.robot.data.body_pos_w[:, self.torso_body_id, :]
        torso_quat = self.robot.data.body_quat_w[:, self.torso_body_id, :]
        head_off_z = 0.41 if self.robot_spec.robot_name == "g1" else 0.40
        # Rotate local head offset `(0.01, 0, head_off_z)` into world frame
        qw, qx, qy, qz = torso_quat[:, 0], torso_quat[:, 1], torso_quat[:, 2], torso_quat[:, 3]
        hx = torso_pos[:, 0] + head_off_z * 2.0 * (qx * qz + qw * qy)
        hy = torso_pos[:, 1] + head_off_z * 2.0 * (qy * qz - qw * qx)
        hz = torso_pos[:, 2] + head_off_z * (1.0 - 2.0 * (qx * qx + qy * qy))
        head_pos = torch.stack([hx, hy, hz], dim=-1).unsqueeze(1)  # (N, 1, 3)

        key_pos = self.robot.data.body_pos_w[:, self.key_body_ids, :]  # (N, K, 3)
        pts = torch.cat([head_pos, key_pos], dim=1)  # (N, 1+K, 3)
        radii = torch.full((1, pts.shape[1]), 0.075, dtype=torch.float32, device=self.device)
        radii[0, 0] = 0.085  # head sphere radius
        radii[0, 1] = 0.115  # torso sphere radius

        # SDF of point `p` to AABB `(center, half)`: length(max(|p - c| - h, 0)) + min(max(|p - c| - h), 0) - radius
        diff = (pts[:, :, None, :] - self.obs_centers_w[:, None, :, :]).abs() - self.obs_halves[:, None, :, :]
        outside = torch.linalg.norm(torch.clamp(diff, min=0.0), dim=-1)
        inside = torch.clamp(diff.amax(dim=-1), max=0.0)
        sdf = outside + inside - radii[:, :, None]  # (N, P, M)
        sdf = torch.where(self.obs_valid[:, None, :], sdf, torch.full_like(sdf, 2.0))
        return sdf.amin(dim=(1, 2))

    def _effective_commands(self) -> torch.Tensor:
        if self.command_state is None:
            return self.commands_5d
        return self.command_state.commands(self.commands_5d)

    def _get_amp_obs(self, cmd=None) -> torch.Tensor:
        q_rel = self.robot.data.joint_pos[:, self.active_joint_ids] - self.default_all_jpos[:, self.active_joint_ids]
        qd = self.robot.data.joint_vel[:, self.active_joint_ids]
        lin_v = self.robot.data.root_lin_vel_b
        ang_v = self.robot.data.root_ang_vel_b
        h = self.robot.data.root_pos_w[:, 2:3]
        proj_g = self.robot.data.projected_gravity_b

        terms = [q_rel, qd, lin_v, ang_v, h, proj_g]
        if self.cfg.obs_mode == "posture_5d":
            if cmd is None:
                cmd = self._effective_commands()
            pids = cmd[:, 4].round().to(torch.long).clamp(0, 2)
            terms.append(torch.nn.functional.one_hot(pids, num_classes=3).to(torch.float32))
            if self.walking is not None:
                data = self.robot.data
                terms.append(foot_features(data.root_pos_w, quat_wxyz_to_yaw_torch(data.root_quat_w),
                                           data.body_pos_w[:, self.foot_body_ids],
                                           data.body_lin_vel_w[:, self.foot_body_ids]))
        return torch.cat(terms, dim=-1)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        ang_v = self.robot.data.root_ang_vel_b
        proj_g = self.robot.data.projected_gravity_b
        q_act = self.robot.data.joint_pos[:, self.active_joint_ids]
        qd_act = self.robot.data.joint_vel[:, self.active_joint_ids]
        pelvis_pos = self.robot.data.root_pos_w
        pelvis_quat = self.robot.data.root_quat_w
        pelvis_z = pelvis_pos[:, 2]

        goal_polar = None
        rays_norm = None
        ref_delta = None
        ref_q = None

        if self.cfg.obs_mode == "perceptive_nav":
            dxy = self.goal_xy_w - pelvis_pos[:, :2]
            dist = torch.linalg.norm(dxy, dim=-1)
            yaw = quat_wxyz_to_yaw_torch(pelvis_quat)
            head_err = torch.atan2(dxy[:, 1], dxy[:, 0]) - yaw
            goal_polar = torch.stack([torch.clamp(dist, max=6.0) / 6.0, torch.cos(head_err), torch.sin(head_err)], dim=-1)

            rays_norm, _ = raycast_boxes_torch(
                pelvis_pos,
                pelvis_quat,
                self.obs_centers_w,
                self.obs_halves,
                self.obs_valid,
                sensor_height_above_pelvis=float(self.robot_spec.sensor_offset_torso[2]),
                sensor_forward_offset=float(self.robot_spec.sensor_offset_torso[0]),
            )
            if self.cfg.ray_noise_std > 0.0:
                rays_norm = (rays_norm + torch.randn_like(rays_norm) * self.cfg.ray_noise_std).clamp(0.0, 1.0)
            if self.cfg.ray_dropout_prob > 0.0:
                drop = torch.rand_like(rays_norm) < self.cfg.ray_dropout_prob
                rays_norm = torch.where(drop, torch.ones_like(rays_norm), rays_norm)

        elif self.cfg.obs_mode == "universal_tracker":
            if self._tracker_ref_q is not None:
                idx = self._tracker_phase_idx % self._tracker_ref_q.shape[0]
                ref_q = self._tracker_ref_q[idx]
                vb = self._tracker_ref_vel_b[idx]
                rz = self._tracker_ref_z[idx]
                ref_delta = torch.stack([vb[:, 0] * 0.02, vb[:, 1] * 0.02, rz, torch.zeros_like(rz)], dim=-1)
            else:
                ref_q = self.default_all_jpos[:, self.active_joint_ids]
                ref_delta = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
                ref_delta[:, 2] = self.robot_spec.nominal_pelvis_z

        cmd = self._effective_commands()
        policy_obs = build_obs_torch(
            self.robot_spec,
            self.cfg.obs_mode,
            ang_v,
            proj_g,
            q_act,
            qd_act,
            self.actions,
            pelvis_z=pelvis_z,
            cmd=cmd,
            goal_polar_b=goal_polar,
            rays_3d_norm=rays_norm,
            ref_root_delta_4d=ref_delta,
            ref_joint_pos_active=ref_q,
            height_error=self.cfg.x2_posture_control,
            heading_error=None if self.command_state is None else self.command_state.error,
        )

        min_sdf = self._compute_3d_obstacle_min_sdf().unsqueeze(-1)
        priv_extra = torch.cat(
            [
                self.robot.data.root_lin_vel_b,
                min_sdf,
                cmd,
            ],
            dim=-1,
        )
        critic_obs = torch.cat([policy_obs, priv_extra], dim=-1)
        amp_obs = self._get_amp_obs(cmd)
        return {"policy": policy_obs, "critic": critic_obs, "amp": amp_obs}

    def _get_rewards(self) -> torch.Tensor:
        lin_v = self.robot.data.root_lin_vel_b
        ang_v = self.robot.data.root_ang_vel_b
        pelvis_pos = self.robot.data.root_pos_w
        pelvis_z = pelvis_pos[:, 2]

        # Common smoothness & energy regularization
        act_rate_pen = torch.sum(torch.square(self.actions - self.prev_actions), dim=-1) * self.cfg.action_rate_penalty
        torques = self.robot.data.applied_torque[:, self.active_joint_ids]
        torque_pen = torch.sum(torch.square(torques), dim=-1) * self.cfg.torque_penalty
        reg = act_rate_pen + torque_pen

        if self.cfg.obs_mode == "vel_3d":
            vel_err = torch.sum(torch.square(lin_v[:, :2] - self.commands_5d[:, :2]), dim=-1)
            yaw_err = torch.square(ang_v[:, 2] - self.commands_5d[:, 2])
            flat_pen = torch.sum(torch.square(self.robot.data.projected_gravity_b[:, :2]), dim=-1) * 1.2
            return 1.5 * torch.exp(-vel_err / 0.25) + 0.8 * torch.exp(-yaw_err / 0.25) - flat_pen - reg

        if self.cfg.obs_mode == "posture_5d":
            # Encourage compact tucked arms when posture == POSTURE_SIDESTEP
            q_can = self.robot.data.joint_pos[:, self.canonical_joint_ids]
            arm_spread = torch.abs(q_can[:, 16]) + torch.abs(q_can[:, 23])  # left & right shoulder_roll
            if self.walking is not None:
                data = self.robot.data
                foot_vel = data.body_lin_vel_w[:, self.foot_body_ids]
                forces = self.contact_sensor.data.net_forces_w[:, self.foot_sensor_ids, 2]
                posture = None
                cmd = self._effective_commands()
                yaw = quat_wxyz_to_yaw_torch(data.root_quat_w)
                yaw_rate = ang_v[:, 2]
                progress_yaw = None
                alignment = None
                if self.command_state is not None:
                    state = self.command_state
                    state.advance(cmd, yaw)
                    progress_yaw = state.target
                    yaw_rate = cmd[:, 2] + state.drift
                    alignment = Alignment(q_can, state.error, state.drift, self.waist_excess)
                if self.squat_schedule is not None:
                    posture = posture_terms(
                        cmd, pelvis_z, data.projected_gravity_b,
                        data.body_quat_w[:, self.torso_body_id], q_can[:, self.waist_index],
                        .5 * (q_can[:, 3] + q_can[:, 9]), self.waist_request, foot_vel, forces,
                        alignment=alignment,
                    )
                reward, metrics = self.walking.task(
                    cmd, yaw, pelvis_pos, yaw_rate, arm_spread,
                    data.body_pos_w[:, self.foot_body_ids], foot_vel, forces,
                    data.root_lin_vel_w[:, 2], data.projected_gravity_b[:, 1], posture=posture,
                    progress_yaw=progress_yaw,
                )
                metrics["steps_per_s"] = metrics.pop("step") / self.step_dt
                self.extras["amp_style_weight"] = metrics["style_gate"]
                self.extras["log"] = {f"gait/{key}": val.mean() for key, val in metrics.items()}
                # One tick per control step, after scoring the action against its own command.
                if self.squat_schedule is not None:
                    self.squat_schedule.advance(self.commands_5d)
                return reward - reg
            vel_err = torch.sum(torch.square(lin_v[:, :2] - self.commands_5d[:, :2]), dim=-1)
            yaw_err = torch.square(ang_v[:, 2] - self.commands_5d[:, 2])
            h_err = torch.square(pelvis_z - self.commands_5d[:, 3])
            is_side = (self.commands_5d[:, 4].round() == POSTURE_SIDESTEP).to(torch.float32)
            side_tuck_rew = is_side * 0.4 * torch.exp(-arm_spread / 0.20)
            return (
                1.4 * torch.exp(-vel_err / 0.25)
                + 0.7 * torch.exp(-yaw_err / 0.25)
                + 1.2 * torch.exp(-h_err / 0.015)
                + side_tuck_rew
                - reg
            )

        if self.cfg.obs_mode == "perceptive_nav":
            dxy = self.goal_xy_w - pelvis_pos[:, :2]
            dist = torch.linalg.norm(dxy, dim=-1)
            progress = (self.prev_goal_dist - dist) / (self.cfg.sim.dt * self.cfg.decimation)
            self.prev_goal_dist.copy_(dist)

            goal_bonus = (dist < 0.28).to(torch.float32) * 3.0
            min_sdf = self._compute_3d_obstacle_min_sdf()
            self.obstacle_hit_buf = min_sdf < -0.02
            # Smooth repulsive barrier within 12cm of 3D overhangs / narrow doorframes
            sdf_pen = torch.clamp(0.12 - min_sdf, min=0.0).square() * 35.0
            collision_pen = self.obstacle_hit_buf.to(torch.float32) * 5.0
            return 1.8 * progress + 0.5 * torch.exp(-dist / 2.5) + goal_bonus - sdf_pen - collision_pen - reg

        # `universal_tracker`
        idx = self._tracker_phase_idx % self._tracker_ref_q.shape[0]
        q_err = torch.sum(torch.square(self.robot.data.joint_pos[:, self.active_joint_ids] - self._tracker_ref_q[idx]), dim=-1)
        z_err = torch.square(pelvis_z - self._tracker_ref_z[idx])
        v_err = torch.sum(torch.square(lin_v[:, :2] - self._tracker_ref_vel_b[idx, :2]), dim=-1)
        self._tracker_phase_idx += 1
        return 1.5 * torch.exp(-q_err / 0.8) + 0.8 * torch.exp(-z_err / 0.02) + 0.8 * torch.exp(-v_err / 0.25) - reg

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        pelvis_z = self.robot.data.root_pos_w[:, 2]
        min_z = 0.34 if self.robot_spec.robot_name == "g1" else 0.28
        # Allow deeper forward torso tilt (cos > 0.35 -> up to ~69 deg) so crouch-ducking is never falsely terminated!
        tilted = self.robot.data.projected_gravity_b[:, 2] > -0.35
        fallen = (pelvis_z < min_z) | tilted
        if self.cfg.obs_mode == "perceptive_nav":
            fallen = fallen | self.obstacle_hit_buf
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return fallen, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None) -> None:
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        if self.walking is not None:
            self.walking.reset(env_ids)
        n = len(env_ids)
        origins = self.scene.env_origins[env_ids]

        # Reset robot root & joints
        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += origins
        self.robot.write_root_pose_to_sim(root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids)
        if self.command_state is not None:
            self.command_state.reset(env_ids, quat_wxyz_to_yaw_torch(root_state[:, 3:7]), .635)
            self.waist_excess[env_ids] = 0.

        jpos = self.default_all_jpos[env_ids].clone()
        jvel = torch.zeros_like(jpos)
        self.robot.write_joint_state_to_sim(jpos, jvel, None, env_ids)

        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.obstacle_hit_buf[env_ids] = False

        # Sample task commands or randomized 3D multi-posture obstacle corridors
        if self.cfg.obs_mode == "vel_3d":
            self.commands_5d[env_ids, 0] = torch.empty(n, device=self.device).uniform_(-0.3, 0.85)
            self.commands_5d[env_ids, 1] = torch.empty(n, device=self.device).uniform_(-0.35, 0.35)
            self.commands_5d[env_ids, 2] = torch.empty(n, device=self.device).uniform_(-0.8, 0.8)
            self.commands_5d[env_ids, 3] = self.robot_spec.nominal_pelvis_z
            self.commands_5d[env_ids, 4] = float(POSTURE_UPRIGHT)

        elif self.cfg.obs_mode == "posture_5d":
            pids = torch.randint(0, 3, (n,), device=self.device)
            self.commands_5d[env_ids, 4] = pids.to(torch.float32)

            # Upright (0), Crouch (1), Sidestep (2)
            vx = torch.where(
                pids == POSTURE_SIDESTEP,
                torch.empty(n, device=self.device).uniform_(-0.12, 0.12),
                torch.where(
                    pids == POSTURE_CROUCH,
                    torch.empty(n, device=self.device).uniform_(0.20, 0.55),
                    torch.empty(n, device=self.device).uniform_(-0.25, 0.85),
                ),
            )
            vy = torch.where(
                pids == POSTURE_SIDESTEP,
                torch.empty(n, device=self.device).uniform_(0.22, 0.42)
                * torch.where(torch.rand(n, device=self.device) > 0.5, 1.0, -1.0),
                torch.empty(n, device=self.device).uniform_(-0.20, 0.20),
            )
            wz = torch.empty(n, device=self.device).uniform_(-0.6, 0.6)
            tz = torch.where(
                pids == POSTURE_CROUCH,
                torch.empty(n, device=self.device).uniform_(self.robot_spec.crouch_pelvis_z, self.robot_spec.nominal_pelvis_z - 0.12),
                torch.full((n,), self.robot_spec.nominal_pelvis_z, device=self.device),
            )
            self.commands_5d[env_ids, 0] = vx
            self.commands_5d[env_ids, 1] = vy
            self.commands_5d[env_ids, 2] = wz
            self.commands_5d[env_ids, 3] = tz
            # Only the training wrapper attaches a motion bank. Plain policy playback starts standing.
            bank = getattr(self, "motion_dataset", None)
            if self.squat_schedule is not None:
                self.waist_request[env_ids] = 0.
                if isinstance(bank, X2MotionDataset):
                    self.squat_schedule.reset(env_ids, self.commands_5d)
                else:
                    self.squat_schedule.cancel(env_ids)
            if self.walking is not None and isinstance(bank, X2MotionDataset):
                selected = env_ids[torch.rand(n, device=self.device) < self.cfg.x2_reference_start_probability]
                if selected.numel():
                    frames, _ = bank.sample_batch(len(selected))
                    pose = torch.cat((bank.anchor_pos_w[frames], bank.anchor_quat_w[frames]), dim=-1)
                    pose[:, :2] = 0.  # keep the environment origin, preserve height and heading
                    vel = torch.cat((bank.anchor_lin_vel_w[frames], bank.anchor_ang_vel_w[frames]), dim=-1)
                    self.reset_to_reference_frames(selected, pose, vel, bank.joint_pos[frames], bank.joint_vel[frames])
                    commands = bank.reset_commands[frames]
                    if self.squat_schedule is not None:
                        commands = reference_commands(commands, pose[:, 2])
                    self.commands_5d[selected] = commands

        elif self.cfg.obs_mode == "perceptive_nav":
            self._randomize_3d_obstacles_for_envs(env_ids, origins)

        elif self.cfg.obs_mode == "universal_tracker" and self._tracker_ref_q is not None:
            self._tracker_phase_idx[env_ids] = torch.randint(
                0, max(1, self._tracker_ref_q.shape[0] - 100), (n,), device=self.device
            )

    def _randomize_3d_obstacles_for_envs(self, env_ids: torch.Tensor, origins: torch.Tensor) -> None:
        """Assign each reset env one of 4 obstacle courses: open, low overhang, narrow doorway, or mixed."""
        n = len(env_ids)
        course_type = torch.randint(0, 4, (n,), device=self.device)
        goal_x = torch.empty(n, device=self.device).uniform_(3.2, 4.6)
        goal_y = torch.empty(n, device=self.device).uniform_(-0.35, 0.35)
        self.goal_xy_w[env_ids, 0] = origins[:, 0] + goal_x
        self.goal_xy_w[env_ids, 1] = origins[:, 1] + goal_y
        self.prev_goal_dist[env_ids] = torch.hypot(goal_x, goal_y)

        self.obs_valid[env_ids] = False

        # Box 0: Suspended low overhang lintel at x ~ 1.5m (active in course_type == 1 or 3)
        has_beam = (course_type == 1) | (course_type == 3)
        clearance = torch.empty(n, device=self.device).uniform_(self.robot_spec.crouch_head_z + 0.05, self.robot_spec.standing_head_z - 0.12)
        beam_hh = 0.22
        self.obs_centers_w[env_ids, 0, 0] = origins[:, 0] + 1.45
        self.obs_centers_w[env_ids, 0, 1] = origins[:, 1]
        self.obs_centers_w[env_ids, 0, 2] = clearance + beam_hh
        self.obs_halves[env_ids, 0] = torch.tensor([0.24, 1.40, beam_hh], device=self.device)
        self.obs_valid[env_ids, 0] = has_beam

        # Box 1 & 2: Narrow doorway walls at x ~ 1.6m (or 2.6m in mixed course_type == 3)
        has_gap = (course_type == 2) | (course_type == 3)
        gap_x = torch.where(course_type == 3, torch.full((n,), 2.65, device=self.device), torch.full((n,), 1.60, device=self.device))
        gap_w = torch.empty(n, device=self.device).uniform_(self.robot_spec.sideways_width + 0.12, self.robot_spec.standing_width - 0.04)
        wall_hy = 0.70
        y_off = 0.5 * gap_w + wall_hy
        for b_idx, sign in ((1, 1.0), (2, -1.0)):
            self.obs_centers_w[env_ids, b_idx, 0] = origins[:, 0] + gap_x
            self.obs_centers_w[env_ids, b_idx, 1] = origins[:, 1] + sign * y_off
            self.obs_centers_w[env_ids, b_idx, 2] = 0.85
            self.obs_halves[env_ids, b_idx] = torch.tensor([0.20, wall_hy, 0.85], device=self.device)
            self.obs_valid[env_ids, b_idx] = has_gap

        # Box 3: Random pillar obstacle (active in course_type == 0 or 3)
        has_pillar = (course_type == 0) | (course_type == 3)
        pil_x = torch.where(course_type == 3, torch.full((n,), 3.55, device=self.device), torch.empty(n, device=self.device).uniform_(1.4, 2.2))
        pil_y = torch.empty(n, device=self.device).uniform_(-0.22, 0.22)
        self.obs_centers_w[env_ids, 3, 0] = origins[:, 0] + pil_x
        self.obs_centers_w[env_ids, 3, 1] = origins[:, 1] + pil_y
        self.obs_centers_w[env_ids, 3, 2] = 0.75
        self.obs_halves[env_ids, 3] = torch.tensor([0.20, 0.20, 0.75], device=self.device)
        self.obs_valid[env_ids, 3] = has_pillar

    # ------------------------------------------------------------------
    # Pure-proprioceptive SuperMimic Tracker helpers (71-D state & RSI)
    # ------------------------------------------------------------------

    def export_71d_robot_state(self) -> torch.Tensor:
        """Export env-origin normalized 71-D canonical robot state `[p, q_wxyz, q_29, v_w, w_w, qd_29]`."""
        root_pos = self.robot.data.root_pos_w - self.scene.env_origins
        root_quat = self.robot.data.root_quat_w
        q_29 = self.robot.data.joint_pos[:, self.canonical_joint_ids]
        root_lin_vel = self.robot.data.root_lin_vel_w
        root_ang_vel = self.robot.data.root_ang_vel_w
        qd_29 = self.robot.data.joint_vel[:, self.canonical_joint_ids]
        return torch.cat((root_pos, root_quat, q_29, root_lin_vel, root_ang_vel, qd_29), dim=-1)

    def reset_to_reference_frames(
        self,
        env_ids: torch.Tensor,
        root_pose_7d: torch.Tensor,
        root_vel_6d: torch.Tensor,
        joint_pos_29: torch.Tensor,
        joint_vel_29: torch.Tensor,
    ) -> None:
        """Reset selected environments directly onto reference motion frames (RSI)."""
        if env_ids.numel() == 0:
            return
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        origins = self.scene.env_origins[env_ids]

        pose_w = root_pose_7d.to(device=self.device, dtype=torch.float32).clone()
        pose_w[:, :3] += origins
        vel_w = root_vel_6d.to(device=self.device, dtype=torch.float32).clone()

        self.robot.write_root_pose_to_sim(pose_w, env_ids)
        self.robot.write_root_velocity_to_sim(vel_w, env_ids)
        if self.command_state is not None:
            self.command_state.reset(env_ids, quat_wxyz_to_yaw_torch(pose_w[:, 3:7]), pose_w[:, 2] - origins[:, 2])
            self.waist_excess[env_ids] = 0.

        jpos = self.default_all_jpos[env_ids].clone()
        jvel = torch.zeros_like(jpos)
        jpos[:, self.canonical_joint_ids] = joint_pos_29.to(device=self.device, dtype=torch.float32)
        jvel[:, self.canonical_joint_ids] = joint_vel_29.to(device=self.device, dtype=torch.float32)
        self.robot.write_joint_state_to_sim(jpos, jvel, None, env_ids)

        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        if self.walking is not None:
            self.walking.reset(env_ids)
        if self.squat_schedule is not None:
            self.squat_schedule.cancel(env_ids)
            self.waist_request[env_ids] = 0.
        self.obstacle_hit_buf[env_ids] = False
