"""Offline URDF `ArticulationCfg` Builders for Unitree G1 and AgiBot Lingxi X2 in IsaacLab v2.3.0."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from che_lab.core.embodiment import CANONICAL_29DOF_JOINTS, CHE_ROOT, get_embodiment_spec


def build_isaaclab_robot_cfg(robot_name: str = "g1", dof_mode: int = 29) -> ArticulationCfg:
    """Create a 100% offline-ready `ArticulationCfg` matched to `EmbodimentSpec` (no Nucleus network needed)."""
    spec = get_embodiment_spec(robot_name, dof_mode=dof_mode)

    if spec.robot_name == "g1":
        urdf_path = str((CHE_ROOT / "descriptions" / "robots" / "g1" / "g1_29dof_rev_1_0_with_rubber_hand.urdf").resolve())
    else:
        urdf_path = str((CHE_ROOT / "descriptions" / "robots" / "x2_ultra" / "x2_ultra_simple_collision.urdf").resolve())

    init_joint_pos: dict[str, float] = {
        jn: float(spec.default_joint_pos_29[i]) for i, jn in enumerate(CANONICAL_29DOF_JOINTS)
    }
    for extra_jn in spec.extra_locked_joints:
        init_joint_pos[extra_jn] = 0.0

    actuators: dict[str, ImplicitActuatorCfg] = {}
    for i, jn in enumerate(CANONICAL_29DOF_JOINTS):
        actuators[jn] = ImplicitActuatorCfg(
            joint_names_expr=[jn],
            effort_limit_sim=float(spec.effort_limit_29[i]),
            velocity_limit_sim=25.0,
            stiffness={jn: float(spec.stiffness_29[i])},
            damping={jn: float(spec.damping_29[i])},
            armature={jn: float(spec.armature_29[i])},
        )

    for extra_jn in spec.extra_locked_joints:
        actuators[extra_jn] = ImplicitActuatorCfg(
            joint_names_expr=[extra_jn],
            effort_limit_sim=5.0,
            velocity_limit_sim=10.0,
            stiffness={extra_jn: 25.0},
            damping={extra_jn: 2.0},
            armature={extra_jn: 0.005},
        )

    return ArticulationCfg(
        spawn=sim_utils.UrdfFileCfg(
            asset_path=urdf_path,
            fix_base=False,
            activate_contact_sensors=True,
            replace_cylinders_with_capsules=True,
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, float(spec.nominal_pelvis_z)),
            joint_pos=init_joint_pos,
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.92,
        actuators=actuators,
    )
