"""CHE Lab: Multi-Posture Humanoid Navigation & Sim-to-Sim / Sim-to-Real Package.

`che_lab.core` is 100% IsaacLab-free (pure PyTorch / NumPy / MuJoCo) so it runs natively
on local Windows (`DRL_env`), Linux GPU servers, and onboard robot computers.
`che_lab.tasks` registers IsaacLab v2.3.0 RL environments when `isaaclab` is available.
"""

from . import core

__all__ = ["core"]
