"""Gymnasium Registration for All CHE Multi-Posture Humanoid Navigation & Tracking Environments."""

from __future__ import annotations

import gymnasium as gym
from isaaclab.utils import configclass

from che_lab.core.x2_nav import TASK as NAV_TASK
from .amp_runner_cfg import build_che_amp_runner_cfg, build_nav_runner_cfg
from .direct_nav_env import CHENavigationDirectEnv, CHENavigationEnvCfg
from .x2_nav_env import X2NavCfg


def _make_cfg_cls(robot: str, dof: int, mode: str, ep_len: float = 16.0, *,
                  posture_control=False, alignment=False):
    @configclass
    class _EnvCfg(CHENavigationEnvCfg):
        robot_name: str = robot
        dof_mode: int = dof
        obs_mode: str = mode
        episode_length_s: float = ep_len
        x2_posture_control: bool = posture_control
        x2_alignment: bool = alignment

    return _EnvCfg


TASK_SPECS = [
    # Unitree G1 (29-DoF default & 23-DoF wrist-frozen variants)
    ("CHE-G1-AMP-Vel-v0", "g1", 29, "vel_3d", 3000),
    ("CHE-G1-AMP-Posture-v0", "g1", 29, "posture_5d", 4000),
    ("CHE-G1-Nav-Perceptive-v0", "g1", 29, "perceptive_nav", 6000),
    ("CHE-G1-AMP-Tracker-v0", "g1", 29, "universal_tracker", 4000),
    ("CHE-G1-23DoF-Tracker-v0", "g1", 23, "universal_tracker", 4000),
    ("CHE-G1-23DoF-Nav-Perceptive-v0", "g1", 23, "perceptive_nav", 6000),
    # AgiBot Lingxi X2 (29-DoF default & 23-DoF wrist-frozen variants)
    ("CHE-X2-AMP-Vel-v0", "x2", 29, "vel_3d", 3000),
    ("CHE-X2-AMP-Posture-v0", "x2", 29, "posture_5d", 4000),
    ("CHE-X2-AMP-Posture-v1", "x2", 29, "posture_5d", 2500),
    ("CHE-X2-AMP-Posture-v2", "x2", 29, "posture_5d", 2500),
    ("CHE-X2-Nav-Perceptive-v0", "x2", 29, "perceptive_nav", 6000),
    ("CHE-X2-AMP-Tracker-v0", "x2", 29, "universal_tracker", 4000),
    ("CHE-X2-23DoF-Tracker-v0", "x2", 23, "universal_tracker", 4000),
    ("CHE-X2-23DoF-Nav-Perceptive-v0", "x2", 23, "perceptive_nav", 6000),
]

TASK_REGISTRY_MAP: dict[str, tuple[type[CHENavigationEnvCfg], object]] = {}

TASK_REGISTRY_MAP[NAV_TASK] = (X2NavCfg, build_nav_runner_cfg)
if NAV_TASK not in gym.registry:
    gym.register(id=NAV_TASK, entry_point="che_lab.tasks.x2_nav_env:X2NavEnv",
                 disable_env_checker=True, kwargs={"env_cfg_entry_point": X2NavCfg})

for _tid, _rob, _dof, _mode, _iters in TASK_SPECS:
    _alignment = _tid == "CHE-X2-AMP-Posture-v2"
    _posture_control = _alignment or _tid == "CHE-X2-AMP-Posture-v1"
    _env_cls = _make_cfg_cls(_rob, _dof, _mode, posture_control=_posture_control, alignment=_alignment)
    _runner_factory = (lambda r=_rob, d=_dof, m=_mode, it=_iters, pc=_posture_control, a=_alignment:
                       build_che_amp_runner_cfg(r, d, m, it, x2_posture_control=pc, x2_alignment=a))
    TASK_REGISTRY_MAP[_tid] = (_env_cls, _runner_factory)
    if _tid not in gym.registry:
        gym.register(
            id=_tid,
            entry_point="che_lab.tasks.direct_nav_env:CHENavigationDirectEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": _env_cls},
        )
