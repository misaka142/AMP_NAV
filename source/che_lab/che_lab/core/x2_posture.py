"""Training-only squat commands and posture objectives for X2 Posture v1."""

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

    def __init__(self, n, device, dt):
        self.dt = dt
        self.ticks = torch.zeros(n, device=device, dtype=torch.long)
        self.enabled = torch.zeros(n, device=device, dtype=torch.bool)
        self.low = torch.full((n,), .635, device=device)
        # Each row specifies a V4 bottom height and a compatible heading speed.
        self.pairs = torch.tensor([
            [.38, 0.], [.40, 0.], [.42, 0.], [.46, 0.], [.49, 0.], [.52, 0.],
            [.40, .15], [.42, .16], [.42, .22], [.44, .25], [.49, .32], [.52, .42],
        ], device=device)

    def reset(self, ids, cmd):
        selected = cmd[ids, 4] == POSTURE_CROUCH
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


class PostureTerms(NamedTuple):
    credit: torch.Tensor
    cost: torch.Tensor
    style: torch.Tensor
    logs: dict[str, torch.Tensor]


def waist_target(request):
    """Bound the X2 pitch PD target (radians) to the URDF interval."""
    return request.clamp(-.314, .314)


def posture_terms(cmd, height, gravity, torso_quat, waist, knees, request, foot_vel, force_z):
    """Positive pitch means forward. All angles are in radians until logging."""
    w, x, y, z = torso_quat.unbind(-1)
    torso = torch.atan2(2. * (w*y - x*z), 1. - 2. * (x*x + y*y))
    pelvis = torch.atan2(gravity[:, 0], -gravity[:, 2])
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
    torso_bad = outside(torso, -.06 + .42*depth, .14 + .74*depth, .32)
    pelvis_bad = outside(pelvis, -.06 + .22*depth, .11 + .46*depth, .23)
    waist_bad = outside(waist, -.06 + .20*depth, .08 + .225*depth, .18)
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
    return PostureTerms(credit, cost, style, logs)
