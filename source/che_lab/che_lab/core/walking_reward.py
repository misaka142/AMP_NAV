"""Phase-free X2 walking reward for flat ground. Feet are ordered left, right."""

import torch

from .embodiment import POSTURE_SIDESTEP


class WalkingReward:
    """Per-foot state, advanced once per control step, in SI units."""

    def __init__(self, num_envs: int, device: str, dt: float):
        self.dt = dt
        self.duration = torch.zeros(num_envs, 2, device=device)
        self.start_xy = torch.zeros(num_envs, 2, 2, device=device)
        self.peak = torch.zeros_like(self.duration)
        self.last_step = torch.zeros_like(self.duration, dtype=torch.bool)
        self.after_flight = torch.zeros_like(self.last_step)

    def reset(self, ids: torch.Tensor) -> None:
        self.duration[ids] = 0
        self.peak[ids] = 0
        self.start_xy[ids] = 0
        self.last_step[ids] = False
        self.after_flight[ids] = False

    def step(
        self, cmd: torch.Tensor, yaw: torch.Tensor, foot_pos_w: torch.Tensor,
        foot_vel_w: torch.Tensor, force_z: torch.Tensor, root_vz: torch.Tensor,
        gravity_y: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Count a step only once the advancing foot touches down."""
        contact = force_z > 10.0
        flight = ~contact.any(dim=1)
        single = ~contact & contact.flip(1)
        speed = torch.linalg.vector_norm(cmd[:, :2], dim=1)
        moving = speed > 0.12
        # After a hop each foot must land before it can start a new swing.
        self.after_flight.copy_((self.after_flight | flight[:, None]) & ~contact)
        swing = single & moving[:, None] & ~self.after_flight
        side = cmd[:, 4] == POSTURE_SIDESTEP
        c, s = yaw.cos(), yaw.sin()
        vx, vy = cmd[:, 0], cmd[:, 1]
        direction = torch.stack([c * vx - s * vy, s * vx + c * vy], dim=1)
        direction = direction / speed.clamp_min(0.12)[:, None]
        xy = foot_pos_w[:, :, :2]
        height = foot_pos_w[:, :, 2]
        lift = height - height.flip(1)
        min_lift = torch.where(side, 0.012, 0.020)[:, None]

        # Only uninterrupted single support can build up swing time.
        travel = ((xy - self.start_xy) * direction[:, None, :]).sum(dim=2)
        landed = (
            contact & moving[:, None] & ~self.last_step
            & (self.duration >= 0.14) & (self.duration <= 0.70)
            & (self.peak >= min_lift) & (travel >= (0.20 * speed).clamp_min(0.04)[:, None])
        )
        step = landed.any(dim=1)
        self.last_step.copy_(torch.where(step[:, None], landed, self.last_step))
        self.start_xy.copy_(torch.where((self.duration == 0)[:, :, None], xy, self.start_xy))
        self.duration.copy_(torch.where(swing, self.duration + self.dt, 0.0))
        self.peak.copy_(torch.where(swing, torch.maximum(self.peak, lift), 0.0))

        # Dense credit during a directed swing, capped in time and gated by the last landing.
        foot_v = foot_vel_w[:, :, :2]
        advance = (foot_v * direction[:, None, :]).sum(dim=2)
        swing_quality = (lift / min_lift).clamp(0, 1) * (advance / speed.clamp_min(0.12)[:, None]).clamp(0, 1)
        swing_quality *= swing & ~self.last_step & (self.duration <= 0.55)
        slip = (torch.linalg.vector_norm(foot_v, dim=2) - 0.10).clamp(0, 1)
        slip = (contact * slip).sum(dim=1)

        # Yaw-aligned lateral width. X2 side steps reach ~0.45 m in the reference clips.
        delta = xy[:, 0] - xy[:, 1]
        width = c * delta[:, 1] - s * delta[:, 0]
        excess = (width - torch.where(side, 0.46, 0.35)).relu() + (0.12 - width).relu()
        reward = (
            0.85 * swing_quality.sum(dim=1) + 3.0 * step.float()
            - 1.5 * flight.float() - 0.7 * slip.clamp_max(1.0)
            - 0.8 * (excess / 0.20).clamp_max(1.0)
            - 1.5 * root_vz.square().clamp_max(0.25)
            - 2.0 * gravity_y.square().clamp_max(0.25)
        )
        return reward, {
            "flight": flight.float(), "single_support": single.any(dim=1).float(),
            "step": step.float(), "width_m": width, "slip_excess_mps": slip,
        }
