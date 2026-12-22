"""Seeded sensor, actuator and dynamics perturbations for simulation only. SI units."""
from dataclasses import dataclass

import numpy as np
import torch

from .x2_nav import CAMERA, DT

PROFILES = {
    "field": dict(delay=2, dropout=.06, holes=.035, scale=1.),
    "stress": dict(delay=3, dropout=.14, holes=.08, scale=2.5),
}

DYNAMICS = {"wide": (.75, 1.30), "grip": (1.08, 1.30)}
RECOVERY_TICKS = 15


def balanced(tilt_x, tilt_y, roll_pitch_rate):
    """Short-term balance window. Independent of the course success criterion."""
    return (abs(tilt_x) < .34) & (abs(tilt_y) < .15) & (roll_pitch_rate < 1.5)


class PushRecovery:
    """Single-episode evaluation on simulator truth, never part of the policy."""
    def __init__(self, expected=1):
        self.expected = expected
        self.push_ticks = []
        self._clear()

    def _clear(self):
        self.start_distance = None
        self.ticks = self.consecutive = self.unstable = 0
        self.recovery = self.progress = self.rebalanced = None

    def start(self, distance, tick=None):
        self._clear()
        self.push_ticks.append(tick)
        self.start_distance = float(distance)

    def step(self, stable, distance):
        if self.start_distance is None:
            return
        self.ticks += 1
        if not stable and self.ticks <= round(1. / DT):
            self.unstable += 1
            # A late excursion invalidates progress recorded before it. Keep the
            # first stable window separately for comparison with legacy reports.
            self.progress = self.rebalanced = None
        self.consecutive = self.consecutive + 1 if stable else 0
        if self.consecutive >= RECOVERY_TICKS:
            if self.recovery is None:
                self.recovery = self.ticks * DT
            if self.unstable and self.rebalanced is None:
                self.rebalanced = self.ticks * DT
            if self.progress is None and self.start_distance - distance >= .20:
                self.progress = self.ticks * DT

    def report(self, completed):
        fired = self.start_distance is not None
        enough = len(self.push_ticks) == self.expected
        return dict(push_applied=fired, push_ticks=list(self.push_ticks), push_count=len(self.push_ticks),
                    expected_pushes=self.expected, recovery_s=self.recovery, recovery_progress_s=self.progress,
                    unstable_ticks_1s=self.unstable if fired else None, rebalanced_at_s=self.rebalanced,
                    post_push_success=(completed and enough and self.progress is not None) if fired else None)


@dataclass(frozen=True)
class Dynamics:
    friction: float
    mass: float
    stiffness: float
    damping: float
    push_x: float
    push_y: float
    delay_ticks: int


def sample_dynamics(profile, seed):
    """One virtual robot per stream. Never consume the layout or sensor RNG."""
    rng = np.random.default_rng(seed + 3167)
    mu = rng.uniform(*DYNAMICS[profile])
    mass, kp, kd = rng.uniform([.95, .95, .90], [1.05, 1.05, 1.10]).tolist()
    angle = rng.uniform(-np.pi, np.pi)
    speed = rng.uniform(.06, .18)
    return Dynamics(mu, mass, kp, kd, float(speed*np.cos(angle)), float(speed*np.sin(angle)),
                    int(rng.integers(12, 41)))


class PushSchedule:
    """Inject one world-frame delta-v per episode, after settling into the gait."""
    def __init__(self, course, delays):
        self.crouch = course in ("beam", "mixed", "corridor", "table")
        self.delays = delays if self.crouch else delays + 100
        self.age = torch.zeros_like(delays)
        self.fired = torch.zeros_like(delays, dtype=torch.bool)

    def reset(self, ids):
        self.age[ids] = 0
        self.fired[ids] = False

    def step(self, height):
        eligible = height <= .51 if self.crouch else torch.ones_like(self.fired)
        self.age = torch.where(eligible, self.age + 1, 0)
        trigger = (self.age >= self.delays) & ~self.fired
        self.fired |= trigger
        return trigger


IMPACT_PROFILES = ("warmup", "challenge", "lateral", "diagonal", "repeat")


@dataclass(frozen=True)
class ImpactPlan:
    kind: str
    first: tuple
    delay: int
    second: tuple = (0., 0.)
    interval: int = 0

    @property
    def count(self):
        return 2 if self.interval else int(self.delay > 0)


def sample_impacts(profile, seed, episode=0):
    """Independent RNG for one stream. Eight adjacent seeds balance type and side."""
    if profile not in IMPACT_PROFILES:
        raise ValueError(f"Unknown impact profile {profile}")
    rng = np.random.default_rng([seed, episode, 821])
    slot = (seed + episode) % 8
    side = 1. if slot % 2 else -1.
    kind = (("moderate", "lateral", "diagonal", "repeat")[slot // 2]
            if profile in ("warmup", "challenge") else profile)
    warm = profile == "warmup"
    delay = int(rng.integers(12, 33))
    if kind == "diagonal":
        speed = rng.uniform(.20, .35) if warm else rng.uniform(.40, .56)
        angle = rng.uniform(.35, .80)
        return ImpactPlan(kind, (float(speed*np.cos(angle)), float(side*speed*np.sin(angle))), delay)
    if kind == "repeat":
        low, high = (.15, .25) if warm else (.25, .42)
        first = (0., side*rng.uniform(low, high))
        angle = rng.uniform(.50, 1.05)
        speed = rng.uniform(low, high)
        second = (float(speed*np.cos(angle)), float(rng.choice([-1., 1.])*speed*np.sin(angle)))
        return ImpactPlan(kind, first, delay, second, int(rng.integers(18, 37)))
    speed = rng.uniform(.18, .36) if warm or kind == "moderate" else rng.uniform(.45, .67)
    return ImpactPlan(kind, (0., side*speed), delay)


class ImpactSchedule:
    """Shared by IsaacLab and MuJoCo. Only the first impact needs a low stance."""
    recovery_ticks = round(1. / DT)

    def __init__(self, profile, n, device, seed):
        self.profile, self.seed = profile, seed
        self.episodes = [0] * n
        self.plans = [None] * n
        self.count = torch.zeros(n, dtype=torch.long, device=device)
        self.age = torch.zeros_like(self.count)
        self.since = torch.zeros_like(self.count)
        self.timing = torch.zeros(n, 2, dtype=torch.long, device=device)
        self.vectors = torch.zeros(n, 2, 2, device=device)
        self.velocity = torch.zeros(n, 2, device=device)
        self.streak = torch.zeros_like(self.count)
        self.credited = torch.zeros(n, device=device, dtype=torch.bool)
        self.origin = torch.zeros(n, device=device)

    @property
    def fired(self):
        return self.count > 0

    def _plan(self, i):
        return sample_impacts(self.profile, self.seed+i, self.episodes[i])

    def reset(self, ids):
        if not len(ids):
            return
        plans = []
        for i in ids.tolist():
            p = self._plan(i)
            self.episodes[i] += 1
            self.plans[i] = p
            plans.append(p)
        self.timing[ids] = self.timing.new_tensor([(p.delay, p.interval) for p in plans])
        self.vectors[ids] = self.vectors.new_tensor([(p.first, p.second) for p in plans])
        for field in (self.count, self.age, self.since, self.velocity, self.streak, self.origin, self.credited):
            field[ids] = 0

    def step(self, height, at_beam=None):
        self.age = torch.where(height <= .51, self.age + 1, 0)
        self.since += self.fired.long()
        delay, interval = self.timing.unbind(1)
        ready = self.age >= delay
        if at_beam is not None:
            ready |= at_beam
        first = (self.count == 0) & (delay > 0) & ready
        second = (self.count == 1) & (interval > 0) & (self.since >= interval)
        trigger = first | second
        self.velocity = torch.where(second[:, None], self.vectors[:, 1], self.vectors[:, 0])
        self.count += trigger.long()
        self.since.masked_fill_(trigger, 0)
        return trigger

    def reward(self, stable, distance, before):
        """Bounded recovery incentive, separate from task completion and policy inputs."""
        hit = self.fired & (self.since == 0)
        self.origin = torch.where(hit, before, self.origin)
        self.streak = torch.where(stable & self.fired, torch.where(hit, 1, self.streak + 1), 0)
        last = self.count == (1 + (self.timing[:, 1] > 0).long())
        advance = (self.origin - distance >= .20) & (self.streak >= RECOVERY_TICKS)
        bonus = last & advance & ~self.credited & (self.since >= self.recovery_ticks - 1)
        self.credited |= bonus
        unstable = self.fired & (self.since < self.recovery_ticks) & ~stable
        return 2. * bonus.float() - .10 * unstable.float()


def lateral_risk(com_y, velocity_y, height, foot_y, support):
    """Lateral capture-point miss in the beam frame, in metres. Reward only."""
    cp = com_y + velocity_y * (height.clamp(.2, 1.2) / 9.81).sqrt()
    lo = foot_y.masked_fill(~support, torch.inf).amin(1)
    hi = foot_y.masked_fill(~support, -torch.inf).amax(1)
    outside = (torch.maximum(lo - cp, cp - hi) - .045).clamp(0., .35)
    return torch.where(support.any(1), outside, .35)


class AdaptiveImpacts(ImpactSchedule):
    """Independent curricula for three push families, plus paired clean lanes."""
    names = ("lateral", "diagonal", "repeat", "beam", "open")
    recovery_ticks = round(2. / DT)
    ranges = ((.18, .30), (.30, .42), (.42, .55), (.55, .67), (.55, .67))

    def __init__(self, n, device, seed):
        super().__init__("adaptive", n, device, seed)
        if n < 10:
            raise ValueError("Adaptive PPO needs at least ten streams")
        clean, other = round(n / 10), round(n / 5)
        counts = [n-2*(clean+other), other, other, clean, clean]
        groups = np.repeat(np.arange(5), counts)
        np.random.default_rng(seed + 801).shuffle(groups)
        self.groups = groups.tolist()
        self.group = torch.as_tensor(groups, device=device)
        self.levels = [1, 1, 1]
        self.target_level = (self.group < 3).long()
        self.active = torch.zeros_like(self.group)
        self.assigned = [0] * n
        self.window = torch.zeros((3, 2), device=device, dtype=torch.long)
        self.totals = torch.zeros((5, 2), device=device, dtype=torch.long)

    def layout(self):
        # Match the goal distribution and the head guard in both clean lanes.
        rng = np.random.default_rng(self.seed + 802)
        n = len(self.groups)
        layout = np.zeros((n, 5), dtype=np.float32)
        layout[:, 0] = 3.65
        turn = rng.random(n) < .6
        layout[turn, :3] = rng.uniform([3.4, -.20, -.035], [3.8, .20, .035], (turn.sum(), 3))
        layout[:, 3:] = rng.uniform([1.60, 1.15], [1.86, 1.18], (n, 2))
        groups = np.asarray(self.groups)
        layout[groups == 4] = layout[groups == 3]
        return layout

    def _plan(self, i):
        g = self.groups[i]
        kind = self.names[g]
        if g >= 3:
            return ImpactPlan(kind, (0., 0.), 0)
        episode = self.episodes[i]
        rng = np.random.default_rng([self.seed+i, episode, 803])
        # Hold out one in ten training episodes at a harder level. No promotion credit.
        level = self.levels[g]
        if (i + episode) % 10 == 0:
            level = 4 if level < 4 else 5
        self.assigned[i] = level
        side = 1. if (i + episode + i//10 + episode//10) % 2 else -1.
        delay = int(rng.integers(12, 33))
        speed = rng.uniform(*self.ranges[level-1])
        if g == 1:
            angle = rng.uniform(.35, .80)
            first = (float(speed*np.cos(angle)), float(side*speed*np.sin(angle)))
        else:
            first = (0., float(side*speed*(.70 if g == 2 and level < 5 else 1.)))
        if g != 2 and level < 5:
            return ImpactPlan(kind, first, delay)
        angle = rng.uniform(.50, 1.05)
        v = rng.uniform(*self.ranges[level-1]) * .70
        second = (float(v*np.cos(angle)), float(rng.choice([-1., 1.])*v*np.sin(angle)))
        return ImpactPlan(kind, first, delay, second, int(rng.integers(18, 37)))

    def reset(self, ids):
        super().reset(ids)
        if len(ids):
            self.active[ids] = self.active.new_tensor([self.assigned[i] for i in ids.tolist()])

    def observe(self, done, success, recovered, levels):
        # IsaacLab resets completed lanes before returning. Use the pre-reset levels.
        strict = done & success & (recovered | (self.group >= 3))
        stats = torch.stack((done, strict), 1).long()
        self.totals.index_add_(0, self.group, stats)
        focus = (levels == self.target_level) & (self.group < 3)
        self.window.index_add_(0, self.group.clamp_max(2), stats * focus[:, None])

    def advance(self):
        stats = {}
        for g, (n, passed) in enumerate(self.window.tolist()):
            if n >= 256:
                delta = int(passed > .75*n) - int(passed < .35*n)
                self.levels[g] = min(5, max(1, self.levels[g] + delta))
                self.window[g].zero_()
            stats[self.names[g]+"_level"] = self.levels[g]
        self.target_level = self.group.new_tensor(self.levels + [0, 0])[self.group]
        for name, (n, passed) in zip(self.names, self.totals.tolist()):
            stats[name+"_episodes"] = n
            stats[name+"_strict"] = passed
        self.totals.zero_()
        return stats

    def state_dict(self):
        return dict(seed=self.seed, episodes=list(self.episodes), levels=list(self.levels), window=self.window.clone())

    def load_state_dict(self, state):
        if self.seed != state["seed"] or len(self.episodes) != len(state["episodes"]):
            raise ValueError("Resume adaptive PPO with the original seed and stream count")
        self.episodes = list(state["episodes"])
        self.levels = list(state["levels"])
        self.target_level = self.group.new_tensor(self.levels + [0, 0])[self.group]
        self.window.copy_(state["window"])



class TransferNoise:
    """One virtual calibration per stream, fresh measurement noise on every sample."""
    def __init__(self, profile, n, device, seed):
        cfg = PROFILES[profile]
        self.delay, self.dropout, self.holes = cfg["delay"], cfg["dropout"], cfg["holes"]
        self.scale = cfg["scale"]
        self.measurement_gain = 1.
        self.rng = torch.Generator(device=device).manual_seed(int(seed) + 701)
        offsets = np.stack([np.random.default_rng(seed+i).uniform(-1, 1, 6) for i in range(n)])
        self.params = torch.tensor(offsets, dtype=torch.float32, device=device) * self.scale
        self.prev = torch.zeros(n, 29, device=device)
        # State stores omega * .25 and joint velocity * .05.
        self.std = self.params.new_tensor([.002]*3 + [.0015]*3 + [.001] + [.001]*29 + [.0015]*29)

    def reset(self, ids):
        self.prev[ids] = 0.

    def sample(self, x):
        return torch.randn(x.shape, generator=self.rng, device=x.device) * (self.scale * self.measurement_gain)

    def depth(self, raw):
        valid = (raw >= CAMERA.near) & (raw <= CAMERA.far)
        z = torch.where(valid, raw, 0.)
        gain = 1. + .005 * self.params[:, 0, None, None]
        noisy = gain*z + self.sample(z) * (.003 + .0015*z.square())
        return torch.where(valid, noisy, 0.)

    def pose(self, pose, origin):
        # Scale error and cross-track drift are measured from this environment's origin.
        delta = pose[:, :2] - origin
        out = pose.clone()
        out[:, :2] += delta * (.002 * self.params[:, 1:2])
        out[:, 1] += delta[:, 0] * .00065 * self.params[:, 2]
        out[:, 2] += .003 * self.params[:, 3]
        return out

    def state(self, state):
        body = state[:, :65]
        body += self.sample(body) * self.std
        return state

    def actuate(self, target):
        # First-order position servo lag plus per-robot response gain error.
        lag = self.scale*.065 + .025 * self.params[:, 4:5]
        command = torch.lerp(target * (1. + .006*self.params[:, 5:6]), self.prev, lag)
        self.prev.copy_(command)
        return command
