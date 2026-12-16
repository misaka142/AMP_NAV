"""Cross-Embodiment Specification for Unitree G1 and AgiBot Lingxi X2.

Provides:
1. Canonical 29-DoF semantic joint ordering shared between Unitree G1 and AgiBot Lingxi X2,
   plus one-flag 23-DoF navigation mode (`dof_mode=23`, freezing the 6 wrist joints).
2. Exact physical parameters (default standing pose, PD stiffness/damping, torque limits,
   joint ranges, link names, and body envelope dimensions) verified against official URDF/MJCF.
3. Exact analytical kinematic retargeting from G1 29-DoF to Lingxi X2 29-DoF
   (including leg-scale root scaling and the exact `-pi/2` elbow zero-pose offset).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence

import numpy as np

# Project root: D:\robot\rework\CHE (or Linux server /home/.../CHE)
CHE_ROOT = Path(__file__).resolve().parents[4]

# Canonical 29-DoF semantic joint order (12 legs + 3 waist + 14 arms)
CANONICAL_29DOF_JOINTS: list[str] = [
    # Left leg (0..5)
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    # Right leg (6..11)
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    # Waist (12..14)
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    # Left arm (15..21)
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    # Right arm (22..28)
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

WRIST_6DOF_NAMES: set[str] = {
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
}

CORE_23DOF_JOINTS: list[str] = [j for j in CANONICAL_29DOF_JOINTS if j not in WRIST_6DOF_NAMES]

# Posture skill IDs for multi-posture AMP & hierarchical navigation
POSTURE_UPRIGHT = 0
POSTURE_CROUCH = 1
POSTURE_SIDESTEP = 2
POSTURE_NAMES: dict[int, str] = {
    POSTURE_UPRIGHT: "upright",
    POSTURE_CROUCH: "crouch",
    POSTURE_SIDESTEP: "sidestep",
}


def build_joint_permutation(src_names: Sequence[str], dst_names: Sequence[str]) -> np.ndarray:
    """Return index array `idx` such that `arr_dst = arr_src[..., idx]`."""
    src_map = {name: i for i, name in enumerate(src_names)}
    missing = [n for n in dst_names if n not in src_map]
    if missing:
        raise KeyError(f"Missing joints in source list: {missing}")
    return np.array([src_map[n] for n in dst_names], dtype=np.int64)


@dataclass(frozen=True)
class EmbodimentSpec:
    """Unified physical and control specification for a humanoid embodiment."""

    robot_name: str                       # "g1" or "x2"
    dof_mode: int                         # 29 or 23
    canonical_joint_names: tuple[str, ...]
    active_joint_names: tuple[str, ...]
    active_indices_in_29: np.ndarray      # (dof_mode,) indices into CANONICAL_29DOF_JOINTS
    frozen_indices_in_29: np.ndarray      # (29 - dof_mode,) indices locked to default_joint_pos_29
    default_joint_pos_29: np.ndarray      # (29,) rad
    stiffness_29: np.ndarray              # (29,) Nm/rad
    damping_29: np.ndarray                # (29,) Nm*s/rad
    effort_limit_29: np.ndarray           # (29,) Nm
    action_scale_29: np.ndarray           # (29,) rad per unit policy output
    joint_lower_29: np.ndarray            # (29,) rad
    joint_upper_29: np.ndarray            # (29,) rad
    armature_29: np.ndarray               # (29,) kg*m^2
    extra_locked_joints: tuple[str, ...]  # e.g. ("head_yaw_joint", "head_pitch_joint") on Lingxi X2
    anchor_body_name: str                 # "torso_link"
    pelvis_body_name: str                 # "pelvis"
    key_body_names: tuple[str, ...]
    foot_body_names: tuple[str, ...]
    nominal_pelvis_z: float               # Standing pelvis height (m)
    crouch_pelvis_z: float                # Deep-crouch pelvis height (m)
    standing_head_z: float                # Top-of-head clearance height when upright (m)
    crouch_head_z: float                  # Top-of-head clearance height when crouching (m)
    standing_width: float                 # Frontal shoulder+arm width (m)
    sideways_width: float                 # Tucked-arm lateral crab-walk thickness (m)
    sensor_offset_torso: tuple[float, float, float]  # Egocentric 3D sensor origin in torso_link frame

    @property
    def num_actions(self) -> int:
        return self.dof_mode

    @property
    def default_active_pos(self) -> np.ndarray:
        return self.default_joint_pos_29[self.active_indices_in_29]

    @property
    def active_action_scale(self) -> np.ndarray:
        return self.action_scale_29[self.active_indices_in_29]

    def expand_action_to_29dof_target(self, raw_action: np.ndarray) -> np.ndarray:
        """Convert `(..., dof_mode)` policy output into `(..., 29)` target joint positions (canonical order)."""
        out_shape = raw_action.shape[:-1] + (29,)
        q_target = np.broadcast_to(self.default_joint_pos_29, out_shape).copy()
        idx = self.active_indices_in_29
        q_target[..., idx] = self.default_joint_pos_29[idx] + raw_action * self.action_scale_29[idx]
        return np.clip(q_target, self.joint_lower_29, self.joint_upper_29)


def _build_g1_arrays() -> dict[str, np.ndarray]:
    """Exact Unitree G1 29-DoF rev_1_0 actuator & limit arrays in CANONICAL_29DOF_JOINTS order."""
    arm_5020 = 0.003609725
    arm_7520_14 = 0.010177520
    arm_7520_22 = 0.025101925
    arm_4010 = 0.00425
    w0 = 10.0 * 2.0 * math.pi
    zeta = 2.0

    def _pd(arm: float) -> tuple[float, float, float]:
        return arm * (w0 ** 2), 2.0 * zeta * arm * w0, arm

    q0 = np.zeros(29, dtype=np.float32)
    kp = np.zeros(29, dtype=np.float32)
    kd = np.zeros(29, dtype=np.float32)
    arm = np.zeros(29, dtype=np.float32)
    eff = np.zeros(29, dtype=np.float32)
    lo = np.zeros(29, dtype=np.float32)
    hi = np.zeros(29, dtype=np.float32)

    limits = {
        "left_hip_pitch_joint": (-2.5307, 2.8798),
        "left_hip_roll_joint": (-0.5236, 2.9671),
        "left_hip_yaw_joint": (-2.7576, 2.7576),
        "left_knee_joint": (-0.087267, 2.8798),
        "left_ankle_pitch_joint": (-0.87267, 0.5236),
        "left_ankle_roll_joint": (-0.2618, 0.2618),
        "right_hip_pitch_joint": (-2.5307, 2.8798),
        "right_hip_roll_joint": (-2.9671, 0.5236),
        "right_hip_yaw_joint": (-2.7576, 2.7576),
        "right_knee_joint": (-0.087267, 2.8798),
        "right_ankle_pitch_joint": (-0.87267, 0.5236),
        "right_ankle_roll_joint": (-0.2618, 0.2618),
        "waist_yaw_joint": (-2.618, 2.618),
        "waist_roll_joint": (-0.52, 0.52),
        "waist_pitch_joint": (-0.52, 0.52),
        "left_shoulder_pitch_joint": (-3.0892, 2.6704),
        "left_shoulder_roll_joint": (-1.5882, 2.2515),
        "left_shoulder_yaw_joint": (-2.618, 2.618),
        "left_elbow_joint": (-1.0472, 2.0944),
        "left_wrist_roll_joint": (-1.97222, 1.97222),
        "left_wrist_pitch_joint": (-1.61443, 1.61443),
        "left_wrist_yaw_joint": (-1.61443, 1.61443),
        "right_shoulder_pitch_joint": (-3.0892, 2.6704),
        "right_shoulder_roll_joint": (-2.2515, 1.5882),
        "right_shoulder_yaw_joint": (-2.618, 2.618),
        "right_elbow_joint": (-1.0472, 2.0944),
        "right_wrist_roll_joint": (-1.97222, 1.97222),
        "right_wrist_pitch_joint": (-1.61443, 1.61443),
        "right_wrist_yaw_joint": (-1.61443, 1.61443),
    }

    defaults = {
        "left_hip_pitch_joint": -0.312,
        "right_hip_pitch_joint": -0.312,
        "left_knee_joint": 0.669,
        "right_knee_joint": 0.669,
        "left_ankle_pitch_joint": -0.363,
        "right_ankle_pitch_joint": -0.363,
        "left_shoulder_pitch_joint": 0.20,
        "right_shoulder_pitch_joint": 0.20,
        "left_shoulder_roll_joint": 0.20,
        "right_shoulder_roll_joint": -0.20,
        "left_elbow_joint": 0.60,
        "right_elbow_joint": 0.60,
    }

    for i, jn in enumerate(CANONICAL_29DOF_JOINTS):
        q0[i] = defaults.get(jn, 0.0)
        lo[i], hi[i] = limits[jn]
        if any(k in jn for k in ("hip_pitch", "hip_roll", "knee")):
            kp[i], kd[i], arm[i] = _pd(arm_7520_22)
            eff[i] = 139.0 if ("hip_roll" in jn or "knee" in jn) else 88.0
        elif "hip_yaw" in jn or "waist_yaw" in jn:
            kp[i], kd[i], arm[i] = _pd(arm_7520_14)
            eff[i] = 88.0
        elif "ankle" in jn or "waist_roll" in jn or "waist_pitch" in jn:
            p, d, a = _pd(arm_5020)
            kp[i], kd[i], arm[i] = 2.0 * p, 2.0 * d, 2.0 * a
            eff[i] = 50.0
        elif "wrist_pitch" in jn or "wrist_yaw" in jn:
            kp[i], kd[i], arm[i] = _pd(arm_4010)
            eff[i] = 5.0
        else:
            kp[i], kd[i], arm[i] = _pd(arm_5020)
            eff[i] = 25.0

    scale = np.clip(0.25 * eff / np.maximum(kp, 1e-4), 0.10, 0.50).astype(np.float32)
    return dict(q0=q0, kp=kp, kd=kd, arm=arm, eff=eff, lo=lo, hi=hi, scale=scale)


def _build_x2_arrays() -> dict[str, np.ndarray]:
    """Exact AgiBot Lingxi X2 Ultra 29-DoF parameters matched to official `x2_ultra.xml`."""
    q0 = np.zeros(29, dtype=np.float32)
    kp = np.zeros(29, dtype=np.float32)
    kd = np.zeros(29, dtype=np.float32)
    arm = np.full(29, 0.03, dtype=np.float32)
    eff = np.zeros(29, dtype=np.float32)
    lo = np.zeros(29, dtype=np.float32)
    hi = np.zeros(29, dtype=np.float32)

    limits = {
        "left_hip_pitch_joint": (-2.704, 2.556),
        "left_hip_roll_joint": (-0.235, 2.906),
        "left_hip_yaw_joint": (-1.8588, 3.6041),
        "left_knee_joint": (0.0, 2.4073),
        "left_ankle_pitch_joint": (-0.803, 0.453),
        "left_ankle_roll_joint": (-0.2967, 0.2967),
        "right_hip_pitch_joint": (-2.704, 2.556),
        "right_hip_roll_joint": (-2.906, 0.235),
        "right_hip_yaw_joint": (-3.6041, 1.8588),
        "right_knee_joint": (0.0, 2.4073),
        "right_ankle_pitch_joint": (-0.803, 0.453),
        "right_ankle_roll_joint": (-0.2967, 0.2967),
        "waist_yaw_joint": (-3.43, 2.2078),
        "waist_roll_joint": (-0.488, 0.488),
        "waist_pitch_joint": (-0.314, 0.314),
        "left_shoulder_pitch_joint": (-3.08, 2.04),
        "left_shoulder_roll_joint": (-0.061, 3.0456),
        "left_shoulder_yaw_joint": (-2.556, 2.556),
        "left_elbow_joint": (-2.3556, 0.0),
        "left_wrist_roll_joint": (-1.5097, 0.724),
        "left_wrist_pitch_joint": (-0.5236, 0.5236),
        "left_wrist_yaw_joint": (-2.556, 2.556),
        "right_shoulder_pitch_joint": (-3.08, 2.04),
        "right_shoulder_roll_joint": (-3.0456, 0.061),
        "right_shoulder_yaw_joint": (-2.556, 2.556),
        "right_elbow_joint": (-2.3556, 0.0),
        "right_wrist_roll_joint": (-0.724, 1.5097),
        "right_wrist_pitch_joint": (-0.5236, 0.5236),
        "right_wrist_yaw_joint": (-2.556, 2.556),
    }

    # Note: on Lingxi X2, q_elbow = 0 is fully extended downward (-Z), and flexing forward is negative!
    defaults = {
        "left_hip_pitch_joint": -0.28,
        "right_hip_pitch_joint": -0.28,
        "left_knee_joint": 0.58,
        "right_knee_joint": 0.58,
        "left_ankle_pitch_joint": -0.30,
        "right_ankle_pitch_joint": -0.30,
        "left_shoulder_pitch_joint": 0.15,
        "right_shoulder_pitch_joint": 0.15,
        "left_shoulder_roll_joint": 0.18,
        "right_shoulder_roll_joint": -0.18,
        "left_elbow_joint": -0.85,
        "right_elbow_joint": -0.85,
    }

    for i, jn in enumerate(CANONICAL_29DOF_JOINTS):
        q0[i] = defaults.get(jn, 0.0)
        lo[i], hi[i] = limits[jn]
        if any(k in jn for k in ("hip_pitch", "hip_roll", "knee")):
            kp[i], kd[i], eff[i] = 120.0, 5.0, 120.0
        elif "hip_yaw" in jn or "waist_yaw" in jn:
            kp[i], kd[i], eff[i] = 80.0, 4.0, 120.0
        elif "ankle_pitch" in jn:
            kp[i], kd[i], eff[i] = 40.0, 2.5, 36.0
        elif "ankle_roll" in jn:
            kp[i], kd[i], eff[i] = 30.0, 2.0, 24.0
        elif "waist_roll" in jn or "waist_pitch" in jn:
            kp[i], kd[i], eff[i] = 60.0, 3.0, 48.0
        elif "shoulder_pitch" in jn or "shoulder_roll" in jn:
            kp[i], kd[i], eff[i] = 35.0, 2.0, 36.0
        elif "shoulder_yaw" in jn or "elbow" in jn or "wrist_yaw" in jn:
            kp[i], kd[i], eff[i] = 25.0, 1.5, 24.0
        else:
            kp[i], kd[i], eff[i] = 10.0, 0.5, 4.8
            arm[i] = 0.005

    scale = np.full(29, 0.25, dtype=np.float32)
    return dict(q0=q0, kp=kp, kd=kd, arm=arm, eff=eff, lo=lo, hi=hi, scale=scale)


def get_embodiment_spec(robot_name: str = "g1", dof_mode: int = 29) -> EmbodimentSpec:
    """Build `EmbodimentSpec` for `"g1"` (Unitree G1) or `"x2"` (AgiBot Lingxi X2), in 29-DoF or 23-DoF mode."""
    key = robot_name.lower().strip()
    if key in ("x2", "x2_ultra", "agibot_x2", "lingxi_x2"):
        key = "x2"
        arr = _build_x2_arrays()
        extra_locked = ("head_yaw_joint", "head_pitch_joint")
        key_bodies = (
            "torso_link",
            "left_ankle_roll_link",
            "right_ankle_roll_link",
            "left_elbow_link",
            "right_elbow_link",
            "left_wrist_roll_link",
            "right_wrist_roll_link",
        )
        nominal_pelvis_z, crouch_pelvis_z = 0.64, 0.46
        standing_head_z, crouch_head_z = 1.24, 0.90
        standing_width, sideways_width = 0.52, 0.26
        sensor_offset = (0.08, 0.0, 0.22)
    elif key in ("g1", "unitree_g1", "g1_29dof"):
        key = "g1"
        arr = _build_g1_arrays()
        extra_locked = ()
        key_bodies = (
            "torso_link",
            "left_ankle_roll_link",
            "right_ankle_roll_link",
            "left_elbow_link",
            "right_elbow_link",
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
        )
        nominal_pelvis_z, crouch_pelvis_z = 0.757, 0.53
        standing_head_z, crouch_head_z = 1.28, 0.90
        standing_width, sideways_width = 0.48, 0.24
        sensor_offset = (0.08, 0.0, 0.24)
    else:
        raise ValueError(f"Unsupported robot_name '{robot_name}'. Choose 'g1' or 'x2'.")

    if dof_mode == 29:
        active_names = tuple(CANONICAL_29DOF_JOINTS)
    elif dof_mode == 23:
        active_names = tuple(CORE_23DOF_JOINTS)
    else:
        raise ValueError(f"dof_mode must be 29 or 23, got {dof_mode}")

    active_idx = build_joint_permutation(CANONICAL_29DOF_JOINTS, active_names)
    active_set = set(active_idx.tolist())
    frozen_idx = np.array([i for i in range(29) if i not in active_set], dtype=np.int64)

    return EmbodimentSpec(
        robot_name=key,
        dof_mode=dof_mode,
        canonical_joint_names=tuple(CANONICAL_29DOF_JOINTS),
        active_joint_names=active_names,
        active_indices_in_29=active_idx,
        frozen_indices_in_29=frozen_idx,
        default_joint_pos_29=arr["q0"],
        stiffness_29=arr["kp"],
        damping_29=arr["kd"],
        effort_limit_29=arr["eff"],
        action_scale_29=arr["scale"],
        joint_lower_29=arr["lo"],
        joint_upper_29=arr["hi"],
        armature_29=arr["arm"],
        extra_locked_joints=extra_locked,
        anchor_body_name="torso_link",
        pelvis_body_name="pelvis",
        key_body_names=key_bodies,
        foot_body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
        nominal_pelvis_z=nominal_pelvis_z,
        crouch_pelvis_z=crouch_pelvis_z,
        standing_head_z=standing_head_z,
        crouch_head_z=crouch_head_z,
        standing_width=standing_width,
        sideways_width=sideways_width,
        sensor_offset_torso=sensor_offset,
    )


def retarget_g1_to_x2_canonical(
    q_g1_29: np.ndarray,
    root_pos_g1: np.ndarray,
    root_quat_wxyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytical kinematic retargeting from Unitree G1 (canonical 29-DoF) to AgiBot Lingxi X2.

    1. Scales root translation `(x, y, z)` by the leg-length ratio (`0.675 / 0.793 = 0.8512`)
       to preserve foot contact without skating.
    2. Maps elbow pitch by the exact mechanical zero-pose offset (`alpha_X2 = beta_G1 - pi/2`),
       since G1 zero-pose has forearms horizontal (+X) while X2 zero-pose has forearms vertical (-Z).
    3. Clips all 29 joints softly inside Lingxi X2 physical joint limits.
    """
    x2_spec = get_embodiment_spec("x2", dof_mode=29)
    leg_scale = 0.675 / 0.793

    q_x2 = np.array(q_g1_29, dtype=np.float32, copy=True)
    l_el = CANONICAL_29DOF_JOINTS.index("left_elbow_joint")
    r_el = CANONICAL_29DOF_JOINTS.index("right_elbow_joint")
    q_x2[..., l_el] = q_g1_29[..., l_el] - 0.5 * math.pi
    q_x2[..., r_el] = q_g1_29[..., r_el] - 0.5 * math.pi

    margin = 0.02
    q_x2 = np.clip(q_x2, x2_spec.joint_lower_29 + margin, x2_spec.joint_upper_29 - margin)

    pos_x2 = np.array(root_pos_g1, dtype=np.float32, copy=True) * leg_scale
    quat_x2 = np.array(root_quat_wxyz, dtype=np.float32, copy=True)
    return q_x2, pos_x2, quat_x2
