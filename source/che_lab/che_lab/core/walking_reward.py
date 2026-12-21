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
        self.double_time = torch.zeros(num_envs, device=device)
        # XY and support evidence from the last 400 ms, advanced once per control tick.
        self.window = max(1, round(.4 / dt))
        self.xy = torch.zeros(self.window, num_envs, 2, device=device)
        self.support = torch.zeros(self.window, num_envs, device=device)
        self.age = torch.zeros(num_envs, device=device)
        self.cursor = 0

    def reset(self, ids: torch.Tensor) -> None:
        self.duration[ids] = 0
        self.peak[ids] = 0
        self.start_xy[ids] = 0
        self.last_step[ids] = False
        self.after_flight[ids] = False
        self.double_time[ids] = 0
        self.age[ids] = 0
        self.support[:, ids] = 0

    def task(self, cmd, yaw, root_pos_w, yaw_rate, arm_spread, foot_pos_w, foot_vel_w,
             force_z, root_vz, gravity_y, *, posture=None, progress_yaw=None):
        """X2 task reward before action/torque costs. Use ground displacement, not body rocking."""
        gait, metrics = self.step(cmd, yaw, foot_pos_w, foot_vel_w, force_z, root_vz, gravity_y)
        xy = root_pos_w[:, :2]
        # At a partial reset the first new sample becomes the origin, never the last episode.
        start = (self.cursor - self.age.long()) % self.window
        origin = self.xy[start, torch.arange(len(cmd), device=cmd.device)]
        delta = torch.where(self.age[:, None] > 0, xy - origin, 0.)
        velocity = delta / (self.dt * self.age.clamp_min(1)[:, None])
        self.xy[self.cursor].copy_(xy)
        # A held leg or a sliding stance foot is not evidence of a load-bearing stride.
        self.support[self.cursor].copy_(metrics.pop("support_credit"))
        self.cursor = (self.cursor + 1) % self.window
        self.age.add_(1).clamp_max_(self.window)
        single = (self.support.mean(0) / .45).clamp_max(1.)

        # Keep step width body-relative, but a spinning pelvis must not rotate the goal.
        heading = yaw if progress_yaw is None else progress_yaw
        c, s = heading.cos(), heading.sin()
        vx, vy = velocity.unbind(-1)
        local = torch.stack((c * vx + s * vy, c * vy - s * vx), -1)
        speed = cmd[:, :2].norm(dim=1)
        moving = speed > .12
        along = (local * cmd[:, :2]).sum(-1) / speed.clamp_min(.12)
        progress = (along / speed.clamp_min(.12)).clamp(-.5, 1.)
        error = (local - cmd[:, :2]).square().sum(-1)
        match = torch.exp(-error / (.12 + .30 * speed).square())
        # Partial credit before the first step. Sliding at the target speed cannot unlock full credit.
        support = .20 + .80 * single
        drive = progress.clamp_min(0.) * support
        gate = torch.where(moving, .05 + .95 * drive, torch.ones_like(speed))
        track = torch.where(moving, 1.45 * match * drive + .65 * progress * support, 1.4 * match)
        height_credit = (.70 * torch.exp(-(root_pos_w[:, 2] - cmd[:, 3]).square() / .015)
                         if posture is None else posture.credit)
        pose = (
            .40 * torch.exp(-(yaw_rate - cmd[:, 2]).square() / .25)
            + height_credit
            + .18 * (cmd[:, 4] == POSTURE_SIDESTEP) * torch.exp(-arm_spread / .20)
        )
        # Reward the first weight shift immediately, then require translation even for leg motion.
        leg_weight = torch.where(self.age < self.window, 1., .2 + .8 * progress.clamp(0., 1.))
        reward = track + pose * (.30 + .70 * gate) + gait - (1. - leg_weight) * gait.clamp_min(0.)
        if posture is not None:
            reward = reward - posture.cost
            gate = gate * posture.style
            metrics.update(posture.logs)
        metrics.update(along_mps=along, style_gate=gate, speed_error_mps=error.sqrt(),
                       stalled=(moving & (self.age >= self.window) & (progress < .20)).float())
        return reward, metrics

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
        double = moving & contact.all(dim=1)
        self.double_time.copy_(torch.where(double, self.double_time + self.dt, 0.))
        # Allow the transfer between feet, then charge progressively through 0.50 s.
        prolonged = ((self.double_time - .22) / .28).clamp(0., 1.)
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
        min_lift = torch.where(side, .010, .015)[:, None]

        # Only uninterrupted single support can build up swing time.
        travel = ((xy - self.start_xy) * direction[:, None, :]).sum(dim=2)
        landed = (
            contact & moving[:, None] & ~self.last_step
            & (self.duration >= .10 - 1e-6) & (self.duration <= .70)
            & (self.peak >= min_lift) & (travel >= (.12 * speed).clamp_min(.03)[:, None])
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
        support_credit = (swing & (self.duration <= .55)).any(-1) * (1. - slip / .25).clamp_min(0.)

        # Yaw-aligned lateral width. X2 side steps reach ~0.45 m in the reference clips.
        delta = xy[:, 0] - xy[:, 1]
        width = c * delta[:, 1] - s * delta[:, 0]
        excess = (width - torch.where(side, 0.46, 0.35)).relu() + (0.12 - width).relu()
        # Reward initial unloading before liftoff. Holding one foot up indefinitely earns nothing.
        load = force_z.clamp_min(0.)
        transfer = (load[:, 0] - load[:, 1]).abs() / load.sum(-1).clamp_min(1.)
        unloading = transfer * double * (1. - prolonged)
        early_swing = (swing & ~self.last_step & (self.duration <= .35)).any(-1)
        reward = (
            .08 * unloading + .12 * early_swing + .55 * swing_quality.sum(dim=1) + 2.5 * step.float()
            - .22 * prolonged - 1.25 * flight.float() - .55 * slip.clamp_max(1.0)
            - 0.8 * (excess / 0.20).clamp_max(1.0)
            - .85 * root_vz.square().clamp_max(.25)
            - 1.2 * gravity_y.square().clamp_max(.25)
        )
        return reward, {
            "flight": flight.float(), "single_support": single.any(dim=1).float(),
            "step": step.float(), "width_m": width, "slip_excess_mps": slip,
            "long_double_support": (prolonged > 0).float(),
            "support_credit": support_credit,
        }
