"""Squat commands and posture objectives shared by X2 Posture v1 and v2."""

from typing import NamedTuple

import torch

from .embodiment import POSTURE_CROUCH, POSTURE_SIDESTEP, POSTURE_UPRIGHT


def reference_commands(commands, height):
    """Old transition clips label the entire upper part of a descent as standing."""
    out = commands.clone()
    transition = (commands[:, 4] == POSTURE_UPRIGHT) & (height < commands[:, 3] - .015)
    out[:, 3] = torch.where(transition, height, commands[:, 3])
    return out


class SquatSchedule:
    """Per-environment command clock, independent of PPO's randomized episode length."""

    def __init__(self, n, device, dt, *, aligned=False):
        self.dt = dt
        self.aligned = aligned
        self.ticks = torch.zeros(n, device=device, dtype=torch.long)
        self.enabled = torch.zeros(n, device=device, dtype=torch.bool)
        self.low = torch.full((n,), .635, device=device)
        # Each row specifies a V4 bottom height and a compatible heading speed.
        pairs = [
            [.38, 0.], [.40, 0.], [.42, 0.], [.46, 0.], [.49, 0.], [.52, 0.],
            [.40, .15], [.42, .16], [.42, .22], [.44, .25], [.49, .32], [.52, .42],
        ]
        if aligned:
            pairs.append([.49, .35])
        self.pairs = torch.tensor(pairs, device=device)

    def reset(self, ids, cmd):
        selected = cmd[ids, 4] == POSTURE_CROUCH
        if self.aligned:
            # Continuous random commands otherwise almost never sample zero yaw or pure axes.
            pure = torch.rand(len(ids), device=cmd.device) < .5
            xy = cmd[ids, :2]
            side = cmd[ids, 4] == POSTURE_SIDESTEP
            cmd[ids, 0] = torch.where(pure & side, 0., xy[:, 0])
            cmd[ids, 1] = torch.where(pure & ~side, 0., xy[:, 1])
            cmd[ids, 2] = torch.where(pure, 0., cmd[ids, 2])
        self.enabled[ids] = selected
        self.ticks[ids] = 0
        pair = self.pairs[torch.randint(len(self.pairs), (len(ids),), device=cmd.device)]
        self.low[ids] = pair[:, 0]
        start = torch.zeros_like(cmd[ids])
        start[:, 0] = pair[:, 1]
        start[:, 3] = .635
        start[:, 4] = POSTURE_UPRIGHT
        cmd[ids] = torch.where(selected[:, None], start, cmd[ids])

    def cancel(self, ids):
        # Reference resets and manually controlled playback own their commands.
        self.enabled[ids] = False

    def advance(self, cmd):
        self.ticks.add_(1)
        t = torch.remainder(self.ticks * self.dt, 8.)
        u = ((torch.minimum(t, 8. - t) - 1.) / 1.9).clamp(0., 1.)
        depth = u**3 * (10. + u * (-15. + 6. * u))
        z = .635 + (self.low - .635) * depth
        pid = torch.where(z <= .52, float(POSTURE_CROUCH), float(POSTURE_UPRIGHT))
        cmd[:, 3] = torch.where(self.enabled, z, cmd[:, 3])
        cmd[:, 4] = torch.where(self.enabled, pid, cmd[:, 4])


class CommandState:
    """v2 per-environment targets. Only the reward tick advances the state."""

    def __init__(self, n, device, dt):
        self.dt = dt
        self.height = torch.full((n,), .635, device=device)
        self.target = torch.zeros(n, device=device)
        self.error = torch.zeros_like(self.target)
        self.drift = torch.zeros_like(self.target)

    def reset(self, ids, yaw, height):
        self.target[ids] = yaw
        self.height[ids] = height
        self.error[ids] = 0.
        self.drift[ids] = 0.

    def commands(self, requested):
        # V4 transitions peak near .25 m/s. Preserve their continuous height signal.
        out = requested.clone()
        dz = requested[:, 3] - self.height
        step = .30 * self.dt
        limited = dz.abs() > step
        z = torch.where(limited, self.height + dz.clamp(-step, step), requested[:, 3])
        out[:, 3] = z
        pid = torch.where(z <= .52, float(POSTURE_CROUCH), float(POSTURE_UPRIGHT))
        out[:, 4] = torch.where(limited, pid, requested[:, 4])
        return out

    def advance(self, cmd, yaw):
        self.height.copy_(cmd[:, 3])
        self.target.add_(cmd[:, 2] * self.dt)
        diff = yaw - self.target
        error = torch.atan2(diff.sin(), diff.cos())
        delta = error - self.error
        # Heading increments in the ground plane, not angular velocity about a tilted body Z.
        rate_error = torch.atan2(delta.sin(), delta.cos()) / self.dt
        self.drift.lerp_(rate_error, self.dt / (.18 + self.dt))
        self.error.copy_(error)


def limit_twist_roll(request):
    """PD targets in yaw, roll order. V4 mocap peaks near 6 deg on each axis."""
    yaw, roll = request.unbind(-1)
    applied = torch.stack((yaw.clamp(-.35, .35), roll.clamp(-.24, .24)), 1)
    return applied, (request - applied).abs().amax(1)


class Alignment(NamedTuple):
    joints: torch.Tensor  # canonical X2 joint order
    heading_error: torch.Tensor
    drift: torch.Tensor
    excess: torch.Tensor


class PostureTerms(NamedTuple):
    credit: torch.Tensor
    cost: torch.Tensor
    style: torch.Tensor
    logs: dict[str, torch.Tensor]


def waist_target(request):
    """Bound the X2 pitch PD target (radians) to the URDF interval."""
    return request.clamp(-.314, .314)


def posture_terms(cmd, height, gravity, torso_quat, waist, knees, request, foot_vel, force_z,
                  *, alignment: Alignment | None = None):
    """Positive pitch means forward. All angles are in radians until logging."""
    w, x, y, z = torso_quat.unbind(-1)
    if alignment is None:
        torso = torch.atan2(2. * (w*y - x*z), 1. - 2. * (x*x + y*y))
        pelvis = torch.atan2(gravity[:, 0], -gravity[:, 2])
    else:
        # ZYX pitch. Dividing by Rzz would inflate the apparent pitch during a roll.
        torso = (2. * (w*y - x*z)).clamp(-1., 1.).asin()
        pelvis = gravity[:, 0].clamp(-1., 1.).asin()
    target = cmd[:, 3]
    err = (height - target).abs()
    # Blend through the descent instead of changing the reward at the class boundary.
    depth = ((.635 - target) / .115).clamp(0., 1.)
    # Broad component retains a slope far from the requested height.
    accuracy = .65 * torch.exp(-(err / .035).square()) + .35 * (1. - err / .20).clamp_min(0.)
    credit = (.70 + depth) * accuracy
    miss = ((err - .015) / .12).clamp(0., 1.)

    def outside(angle, low, high, scale):
        return ((torch.relu(low - angle) + torch.relu(angle - high)) / scale).clamp_max(1.).square()

    # The V4 references use ~0 rad upright and .55-.82 rad torso pitch in low poses.
    # Check the pelvis and the waist separately so compensating bends do not cancel.
    if alignment is None:
        torso_bad = outside(torso, -.06 + .42*depth, .14 + .74*depth, .32)
        pelvis_bad = outside(pelvis, -.06 + .22*depth, .11 + .46*depth, .23)
        waist_bad = outside(waist, -.06 + .20*depth, .08 + .225*depth, .18)
    else:
        # V4 has two distinct moving families: .40 m at .15 m/s (16 + 17 deg)
        # and .495 m at ~.3 m/s (28 + 17 deg). At .52 m a deep descent is
        # still halfway through, unlike a held half squat at the same height.
        drop = (.635 - target).clamp_min(0.)
        # The .46 m / .225 m/s clip already uses 43 deg of forward flexion.
        fast = ((cmd[:, 0] - .20) / .05).clamp(0., 1.) * ((target - .43) / .03).clamp(0., 1.)
        shallow = (drop / .135).clamp_max(1.)
        deep_fraction = (drop / .235).clamp_max(1.)
        hip_ref = torch.lerp(.28 * deep_fraction, .49 * shallow, fast)
        waist_ref = .30 * torch.lerp(deep_fraction, shallow, fast)
        # Tolerance covers adjacent clips and normal weight transfer during gait.
        margin = .06 + .075 * depth
        pelvis_bad = outside(pelvis, hip_ref - margin, hip_ref + margin, .22)
        waist_bad = outside(waist, waist_ref - margin, waist_ref + margin, .18)
        center = hip_ref + waist_ref
        torso_bad = outside(torso, center - 1.3*margin, center + 1.3*margin, .25)
    overdrive = ((request - waist_target(request)).abs() / .22).clamp_max(1.)
    # Conservative lower envelope from V4 bent-knee poses (112 deg at .38 m).
    knee_shortfall = ((1.82 - 4.1*(target - .38) - knees) / .35).clamp(0., 1.) * depth
    planted = (cmd[:, :2].norm(dim=1) < .02) & (cmd[:, 2].abs() < .02)
    both = (force_z > 10.).all(dim=1)
    foot_speed = foot_vel[:, :, :2].norm(dim=2).amax(dim=1)
    shuffle = planted * torch.maximum((~both).float(), ((foot_speed - .025) / .12).clamp(0., 1.))
    cost = (.9*depth*miss + .65*torso_bad + .32*pelvis_bad + .35*waist_bad
            + .25*overdrive + .28*knee_shortfall + .55*shuffle)
    # Modulate style reward, never the discriminator's expert labels or the task cost.
    style = (1. - .8*miss) * (1. - .75*torso_bad) * (1. - .65*shuffle)

    def mean_on(values, mask):
        return (values * mask).sum() / mask.sum().clamp_min(1)

    deep = target <= .441
    upright = (target >= .63) & (cmd[:, 4] == POSTURE_UPRIGHT)
    side = cmd[:, 4] == POSTURE_SIDESTEP
    logs = {
        "height_error_m": err,
        "deep_height_error_m": mean_on(err, deep),
        "deep_fraction": deep.float().mean(),
        "planted_double_support": mean_on(both.float(), planted & deep),
        "torso_pitch_deg": torso.rad2deg(),
        "upright_back_deg": mean_on((-torso).relu().rad2deg(), upright),
        "side_back_deg": mean_on((-torso).relu().rad2deg(), side),
        "waist_limit_fraction": (waist.abs() >= .31).float().mean(),
        "waist_overdrive": (overdrive > 0.).float().mean(),
    }
    if alignment is not None:
        q = alignment.joints
        roll = torch.atan2(2. * (w*x + y*z), 1. - 2. * (x*x + y*y))
        hip_roll = torch.atan2(-gravity[:, 1], -gravity[:, 2])
        twist, bend = q[:, 12], q[:, 13]
        split = (q[:, 15] - q[:, 22]).abs()
        # Keep normal reciprocal swing. V4 shoulder pitch separation peaks near
        # 27 deg in upright mocap and 6 deg in the low hold of a crouch walk.
        arm_allowance = .50 - .26 * depth
        low = (target <= .521) & ~planted

        def excess(value, tolerance, scale):
            u = (value.abs() - tolerance).relu() / scale
            return u.square() / (1. + u.square())

        lateral = (.49 * excess(roll, .045, .115) + .38 * excess(bend, .045, .115)
                   + .22 * excess(hip_roll, .055, .13))
        twist_cost = .34 * excess(twist, .085, .17)
        arms = .32 * excess(split, arm_allowance, .44)
        direction = (.48 * excess(alignment.heading_error, .07, .25)
                     + .38 * excess(alignment.drift, .12, .35))
        drive = .18 * (alignment.excess / .25).clamp_max(1.)
        cost = cost + lateral + twist_cost + arms + direction + drive
        # An LS discriminator score cannot substitute for balanced, directed motion.
        quality = torch.exp(-1.4 * (lateral + twist_cost + arms) - 1.8 * direction)
        style = style * quality
        logs.update(
            upright_roll_deg=mean_on(roll.abs().rad2deg(), upright),
            side_roll_deg=mean_on(roll.abs().rad2deg(), side),
            low_roll_deg=mean_on(roll.abs().rad2deg(), low),
            low_waist_yaw_deg=mean_on(twist.abs().rad2deg(), low),
            low_arm_split_deg=mean_on(split.rad2deg(), low),
            low_fraction=low.float().mean(),
            low_heading_error_deg=mean_on(alignment.heading_error.abs().rad2deg(), low),
            low_drift_deg_s=mean_on(alignment.drift.abs().rad2deg(), low),
            heading_error_deg=alignment.heading_error.abs().rad2deg(),
            roll_yaw_overdrive=(alignment.excess > 0.).float().mean(),
            alignment_style=quality,
        )
    return PostureTerms(credit, cost, style, logs)
