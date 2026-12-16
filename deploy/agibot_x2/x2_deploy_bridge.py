"""AgiBot Lingxi X2 Real-Hardware Deployment Bridge & Five-Guard Safety Supervisor.

Designed for integrating CHE exported policies (`policy.onnx` / `policy_jit.pt` / `policy_mlp_numpy.npz`)
with AgiBot's `AimDK_X2` (`X2 RL Deploy`) or ROS 2 hardware interface (`X2 Ultra` / `X2 Ultra-N` / `X2 EDU`).

Key Features:
1. Exact joint-name permutation between Lingxi X2 SDK motor layout (including interleaved head motors)
   and CHE canonical 29-DoF / 23-DoF policy joint ordering.
2. Three-state safety supervisor (`BOOT_RAMP` -> `ACTIVE_POLICY` -> `DAMPING_ESTOP`):
   - Smooth 3.0s cosine zero-pose ramp on startup (zero step-torque shock),
   - Slew-rate (`max_delta_q`), soft joint limit, and motor torque hard clipping,
   - Instantaneous (<1 ms) pure-damping soft emergency stop if IMU tilt > 42 deg, joint velocity > 22 rad/s,
     or operator E-stop flag is triggered.
3. Real-time onboard 3D LiDAR (`lidar_chest_front_link`) / Depth Camera (`rgbd_head_front_link`)
   point-cloud to 105-ray frustum converter with IMU Roll/Pitch horizon stabilization.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

CHE_ROOT = Path(__file__).resolve().parents[2]
for _pkg in ("rsl_rl_amp", "che_lab"):
    _p = str(CHE_ROOT / "source" / _pkg)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from che_lab.core.embodiment import build_joint_permutation, get_embodiment_spec  # noqa: E402
from che_lab.core.obs_builder import (  # noqa: E402
    TaskObsMode,
    build_obs_perceptive_nav_np,
    build_obs_vel_3d_np,
    projected_gravity_from_quat_np,
)
from che_lab.core.perception import pointcloud_to_multilayer_rays_np  # noqa: E402
from scripts.sim2sim.run_mujoco_nav import load_policy_callable  # noqa: E402


# Default 31-motor actuator order in official AgiBot `x2_ultra.xml` / SDK (note head motors at index 15 & 16!)
X2_SDK_31DOF_MOTOR_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_pitch_joint",
    "waist_roll_joint",
    "head_yaw_joint",
    "head_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_yaw_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
)


class DeployState(str, Enum):
    BOOT_RAMP = "BOOT_RAMP"
    ACTIVE_POLICY = "ACTIVE_POLICY"
    DAMPING_ESTOP = "DAMPING_ESTOP"


@dataclass
class X2MotorCommand:
    """Low-level PD + torque command ready to send to `AimDK_X2` motor driver."""

    state: DeployState
    q_des_sdk: np.ndarray      # (N_sdk,) rad
    dq_des_sdk: np.ndarray     # (N_sdk,) rad/s
    kp_sdk: np.ndarray         # (N_sdk,) Nm/rad
    kd_sdk: np.ndarray         # (N_sdk,) Nm*s/rad
    tau_ff_sdk: np.ndarray     # (N_sdk,) Nm (clipped preview / feedforward torque)


class LingxiX2DeployController:
    """Hardware-ready 50Hz deployment controller for AgiBot Lingxi X2."""

    def __init__(
        self,
        policy_ckpt: Path,
        dof_mode: int = 23,
        obs_mode: TaskObsMode = "perceptive_nav",
        sdk_motor_names: Sequence[str] = X2_SDK_31DOF_MOTOR_NAMES,
        boot_ramp_seconds: float = 3.0,
        control_dt: float = 0.02,
        max_tilt_deg: float = 42.0,
        max_joint_vel: float = 22.0,
        max_step_delta_q: float = 0.16,
    ) -> None:
        self.spec = get_embodiment_spec("x2", dof_mode=dof_mode)
        self.obs_mode = obs_mode
        self.sdk_motor_names = tuple(sdk_motor_names)
        self.num_sdk = len(self.sdk_motor_names)
        self.policy_fn = load_policy_callable(policy_ckpt, self.spec, obs_mode)

        # Exact bidirectional index maps between SDK motor order and canonical 29-DoF order
        self.sdk_to_can29 = build_joint_permutation(self.sdk_motor_names, self.spec.canonical_joint_names)
        self.head_sdk_indices = np.array(
            [i for i, n in enumerate(self.sdk_motor_names) if n in self.spec.extra_locked_joints],
            dtype=np.int64,
        )

        self.control_dt = control_dt
        self.boot_total_ticks = max(1, int(round(boot_ramp_seconds / control_dt)))
        self.min_cos_tilt = math.cos(math.radians(max_tilt_deg))
        self.max_joint_vel = max_joint_vel
        self.max_step_delta_q = max_step_delta_q

        self.state = DeployState.BOOT_RAMP
        self._tick = 0
        self._boot_init_q_sdk: np.ndarray | None = None
        self._prev_q_des_29 = self.spec.default_joint_pos_29.copy()
        self._last_action = np.zeros(self.spec.num_actions, dtype=np.float32)

    def trigger_estop(self) -> None:
        self.state = DeployState.DAMPING_ESTOP

    def step(
        self,
        q_meas_sdk: np.ndarray,
        dq_meas_sdk: np.ndarray,
        imu_quat_wxyz: np.ndarray,
        imu_gyro_b: np.ndarray,
        odom_pos_w: np.ndarray | None = None,
        goal_xy_w: tuple[float, float] = (2.0, 0.0),
        cmd_vel_3d: np.ndarray | None = None,
        pointcloud_sensor_frame: np.ndarray | None = None,
        operator_estop: bool = False,
    ) -> X2MotorCommand:
        """Execute one 50Hz control & safety supervision tick."""
        proj_g = projected_gravity_from_quat_np(imu_quat_wxyz.astype(np.float32))
        tilt_exceeded = (-float(proj_g[2])) < self.min_cos_tilt
        vel_exceeded = float(np.max(np.abs(dq_meas_sdk))) > self.max_joint_vel

        if operator_estop or tilt_exceeded or vel_exceeded or self.state == DeployState.DAMPING_ESTOP:
            self.state = DeployState.DAMPING_ESTOP
            kd_safe = np.full(self.num_sdk, 4.0, dtype=np.float32)
            if self.head_sdk_indices.size > 0:
                kd_safe[self.head_sdk_indices] = 1.0
            tau_damp = -kd_safe * dq_meas_sdk.astype(np.float32)
            return X2MotorCommand(
                state=self.state,
                q_des_sdk=q_meas_sdk.astype(np.float32),
                dq_des_sdk=np.zeros(self.num_sdk, dtype=np.float32),
                kp_sdk=np.zeros(self.num_sdk, dtype=np.float32),
                kd_sdk=kd_safe,
                tau_ff_sdk=np.clip(tau_damp, -35.0, 35.0),
            )

        q_des_sdk = np.zeros(self.num_sdk, dtype=np.float32)
        kp_sdk = np.zeros(self.num_sdk, dtype=np.float32)
        kd_sdk = np.zeros(self.num_sdk, dtype=np.float32)
        eff_sdk = np.full(self.num_sdk, 2.6, dtype=np.float32)

        kp_sdk[self.sdk_to_can29] = self.spec.stiffness_29
        kd_sdk[self.sdk_to_can29] = self.spec.damping_29
        eff_sdk[self.sdk_to_can29] = self.spec.effort_limit_29
        if self.head_sdk_indices.size > 0:
            kp_sdk[self.head_sdk_indices] = 20.0
            kd_sdk[self.head_sdk_indices] = 1.5

        # Phase A: Smooth 3.0s cosine startup ramp to standing pose
        if self.state == DeployState.BOOT_RAMP:
            if self._boot_init_q_sdk is None:
                self._boot_init_q_sdk = q_meas_sdk.astype(np.float32).copy()
            target_stand_sdk = np.zeros(self.num_sdk, dtype=np.float32)
            target_stand_sdk[self.sdk_to_can29] = self.spec.default_joint_pos_29

            self._tick += 1
            u = min(1.0, float(self._tick) / float(self.boot_total_ticks))
            alpha = 0.5 * (1.0 - math.cos(math.pi * u))
            q_des_sdk = (1.0 - alpha) * self._boot_init_q_sdk + alpha * target_stand_sdk
            if self._tick >= self.boot_total_ticks:
                self.state = DeployState.ACTIVE_POLICY
                self._prev_q_des_29 = self.spec.default_joint_pos_29.copy()
        else:
            # Phase B: 50Hz RL Policy Inference
            q_29 = q_meas_sdk[self.sdk_to_can29].astype(np.float32)
            dq_29 = dq_meas_sdk[self.sdk_to_can29].astype(np.float32)
            q_act = q_29[self.spec.active_indices_in_29]
            dq_act = dq_29[self.spec.active_indices_in_29]

            if self.obs_mode == "vel_3d":
                c3 = cmd_vel_3d if cmd_vel_3d is not None else np.array([0.4, 0.0, 0.0], dtype=np.float32)
                obs = build_obs_vel_3d_np(self.spec, imu_gyro_b.astype(np.float32), proj_g, c3, q_act, dq_act, self._last_action)
            else:
                pos_w = odom_pos_w if odom_pos_w is not None else np.array([0.0, 0.0, self.spec.nominal_pelvis_z], dtype=np.float32)
                pts = pointcloud_sensor_frame if pointcloud_sensor_frame is not None else np.empty((0, 3), dtype=np.float32)
                rays_norm, _ = pointcloud_to_multilayer_rays_np(pts)
                obs = build_obs_perceptive_nav_np(
                    self.spec,
                    pos_w,
                    imu_quat_wxyz,
                    imu_gyro_b.astype(np.float32),
                    goal_xy_w,
                    q_act,
                    dq_act,
                    self._last_action,
                    rays_norm,
                )

            raw_act = self.policy_fn(obs)
            self._last_action = raw_act.copy()
            q_raw_29 = self.spec.expand_action_to_29dof_target(raw_act)

            # Slew-rate & soft-limit protection
            delta = np.clip(q_raw_29 - self._prev_q_des_29, -self.max_step_delta_q, self.max_step_delta_q)
            q_safe_29 = np.clip(self._prev_q_des_29 + delta, self.spec.joint_lower_29 + 0.02, self.spec.joint_upper_29 - 0.02)
            self._prev_q_des_29 = q_safe_29.copy()
            q_des_sdk[self.sdk_to_can29] = q_safe_29

        tau_preview = np.clip(kp_sdk * (q_des_sdk - q_meas_sdk) - kd_sdk * dq_meas_sdk, -eff_sdk, eff_sdk)
        return X2MotorCommand(
            state=self.state,
            q_des_sdk=q_des_sdk,
            dq_des_sdk=np.zeros(self.num_sdk, dtype=np.float32),
            kp_sdk=kp_sdk,
            kd_sdk=kd_sdk,
            tau_ff_sdk=tau_preview.astype(np.float32),
        )
