"""X2 flat-course navigation. Time and camera stamps are integer 50 Hz ticks."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn.functional as F

from .x2_posture import limit_twist_roll, waist_target


TASK = "CHE-X2-Nav-GTrXL-v0"
DT = .02
VISION_PERIOD = 5
BODY_DIM = 94
STATE_DIM = BODY_DIM + 3 + 3 + 1
GOAL_RADIUS = .28
POST_SIZE = (.30, .30, 1.60)


def course_layout(course, n, seed, *, distill=False, offset_beam=False):
    """Goal x/y, yaw, obstacle x/y. Corridor appends beam x, underside and door x."""
    rng = np.random.default_rng(seed)
    if offset_beam and course != "beam":
        raise ValueError("Offset goals require the beam course")
    if course == "beam" and distill:
        pairs = course_layout(course, (n + 1) // 2, seed, offset_beam=offset_beam)
        return np.repeat(pairs, 2, axis=0)[:n]
    layout = np.zeros((n, 5), dtype=np.float32)
    layout[:, 0] = 3.
    if course == "straight" and distill:
        # Include the 3 m test and distances on both sides of the first beam course.
        layout[:, 0] = rng.uniform(2.4, 4.2, n)
        fixed = (3., 2.65, 3.25, 3.65, 4.2)
        layout[:len(fixed), 0] = fixed[:n]
    elif course == "turn":
        layout[:, :3] = rng.uniform([2.4, -.65, -.14], [3.8, .65, .14], (n, 3))
    elif course == "pillar":
        layout[:, 0] = 4.2
        layout[:, 3] = rng.uniform(1.65, 1.85, n)
        layout[:, 4] = rng.uniform(.08, .15, n) * np.where(np.arange(n) % 2, -1., 1.)
    elif course == "corridor":
        layout = np.zeros((n, 8), dtype=np.float32)
        layout[:, 5] = rng.uniform(1.64, 1.80, n)
        layout[:, 6] = rng.uniform(1.15, 1.18, n)
        layout[:, 7] = layout[:, 5] + rng.uniform(3.95, 4.35, n)
        layout[:, 3] = layout[:, 7] + rng.uniform(4.35, 4.85, n)
        layout[:, 4] = rng.uniform(.08, .15, n) * np.where(np.arange(n) % 2, -1., 1.)
        layout[:, 0] = layout[:, 3] + rng.uniform(2.4, 2.65, n)
    elif course == "mixed":
        # As corridor, followed by jamb centre y and optional second post x/y.
        from itertools import permutations
        layout = np.zeros((n, 11), dtype=np.float32)
        orders = list(permutations("BDP"))
        rng.shuffle(orders)
        for i, row in enumerate(layout):
            order = orders[i % 6]
            x = rng.uniform(2.52, 2.78) if order[0] == "D" else rng.uniform(1.66, 1.82)
            for j, obstacle in enumerate(order):
                if j:
                    x += rng.uniform(5.7, 6.2) if order[j-1] == "P" else rng.uniform(4.45, 4.95)
                row[{"P":3, "B":5, "D":7}[obstacle]] = x
            if (i // 6) % 2:
                x += rng.uniform(4.55, 5.05)
                row[9] = x
            row[0] = x + rng.uniform(2.65, 3.05)
            row[1:3] = rng.uniform([-.38, -.045], [.38, .045])
            slope = row[1]/row[0]
            row[4] = row[3]*slope + rng.choice([-1,1])*rng.uniform(.10,.18)
            row[6] = rng.uniform(1.15,1.19)
            row[8] = row[7]*slope + rng.uniform(-.11,.11)
            row[10] = row[9]*slope + rng.choice([-1,1])*rng.uniform(.10,.18)
    elif course == "door":
        layout[:, 0] = 6.
        layout[:, 2] = rng.uniform(-.05, .05, n)
        layout[:, 3] = rng.uniform(2.48, 2.72, n)
    elif course == "table":
        from .x2_table import BOTTOM_RANGE, LENGTH_RANGE, WIDTH_RANGE
        # Front edge, underside, along-track length and clear gap between legs.
        layout = np.zeros((n, 7), dtype=np.float32)
        layout[:, 0] = 4.65
        layout[:, 3:] = rng.uniform(*zip((1.45, 1.60), BOTTOM_RANGE, LENGTH_RANGE, WIDTH_RANGE), (n, 4))
    elif course == "beam":
        layout[:, 0] = 3.65
        layout[:, 3] = rng.uniform(1.64, 1.80, n)
        layout[:, 4] = rng.uniform(1.15, 1.18, n)
        if offset_beam:
            i = np.arange(n)
            layout[:, 0] = np.array([3.40, 3.55, 3.75])[(i//2) % 3]
            side = np.where(i % 2, -1., 1.)
            layout[:, 1] = .20 * side
            layout[:, 2] = .035 * side
    elif course != "straight":
        raise ValueError(f"Unknown course {course}")
    return layout


def pillar_contact(history):
    """Nonzero pillar reaction on any physics substep, including transient impacts."""
    return history.abs().flatten(1).amax(dim=1) > 0.


def course_steering(x, y, sin_yaw):
    """Blend goal tracking into start-heading feedback as the robot brakes."""
    gate = ((x - .30) / .60).clamp(0., 1.)
    turn = (y / x.clamp_min(.8)).clamp(-.48, .48) * gate - .35 * (1. - gate) * sin_yaw
    lateral = (y * .45).clamp(-.18, .18) * gate
    return lateral, turn


def ankle_brake(state, stop=None):
    """Extra ankle pitch target in radians, gated by signed longitudinal error."""
    remaining = state[:, 94] * state[:, 95]
    near = ((.28 - remaining) / .18).clamp(0., 1.)
    # g_x is the forward tilt sine, omega_y is stored with a 1/4 scale.
    feedback = .9 * (state[:, 3] - .10) + .2 * 4 * state[:, 1]
    if stop is not None:
        return torch.where(stop, (feedback + .055).clamp(0., .18), near * feedback.clamp(0., .12))
    return near * feedback.clamp(0., .12)


@dataclass(frozen=True)
class HeadCamera:
    # Nominal 1280x800 mode reduced to 64x40 before vertical padding.
    width: int = 64
    height: int = 40
    fx: float = 32.
    fy: float = 32.
    cx: float = 31.5
    cy: float = 19.5
    near: float = .15
    far: float = 6.
    # rgbd_head_front joint on head_pitch_link. Local +Z is assumed optical forward.
    position: tuple = (.05761, -.011183, -.04837)
    pitch: float = 2.2689 - math.pi / 2

    @property
    def rotation(self):
        # IsaacLab world camera convention (+X forward, +Z up), wxyz.
        return (math.cos(self.pitch / 2), 0., math.sin(self.pitch / 2), 0.)

    def letterbox(self):
        scale = min(64 / self.width, 48 / self.height)
        w, h = round(self.width * scale), round(self.height * scale)
        left, top = (64 - w) // 2, (48 - h) // 2
        sx, sy = w / self.width, h / self.height
        intrinsics = (self.fx * sx, self.fy * sy, (self.cx + .5) * sx - .5 + left,
                      (self.cy + .5) * sy - .5 + top)
        return (h, w), (left, 64 - w - left, top, 48 - h - top), intrinsics


CAMERA = HeadCamera()


def depth_channels(depth, camera=CAMERA, *, millimeters=False):
    """Axial depth [N,H,W] to [N,2,48,64]. Zero depth always denotes invalid."""
    if depth.ndim != 3 or depth.shape[1:] != (camera.height, camera.width):
        raise ValueError("depth dimensions do not match camera intrinsics")
    z = depth.float() * (.001 if millimeters else 1.)
    valid = torch.isfinite(z) & (z >= camera.near) & (z <= camera.far)
    z = torch.where(valid, z / camera.far, 0.)
    pair = torch.stack((z, valid.float()), dim=1)
    size, pad, _ = camera.letterbox()
    if size != depth.shape[1:]:
        pair = F.interpolate(pair, size=size, mode="nearest-exact")
    return F.pad(pair, pad)


class DepthStream:
    """One pending capture per environment. Never replay a pre-reset or stale capture."""

    def __init__(self, n, device, delay=1, dropout=.03, holes=.015):
        if not 0 <= delay < VISION_PERIOD:
            raise ValueError("delay must be less than one camera period")
        self.delay, self.dropout, self.holes = delay, dropout, holes
        self.image = torch.zeros(n, 2, 48, 64, device=device)
        self.pending = torch.zeros_like(self.image)
        self.stamp = torch.full((n,), -1, device=device, dtype=torch.long)
        self.pending_stamp = self.stamp.clone()

    def reset(self, ids):
        self.image[ids] = 0
        self.stamp[ids] = -1
        self.pending_stamp[ids] = -1

    def update(self, tick, capture=None):
        if capture is not None:
            sample = depth_channels(capture)
            if self.holes:
                sample *= (torch.rand_like(sample[:, :1]) >= self.holes)
            accept = sample[:, 1].flatten(1).any(1)
            if self.dropout:
                accept &= torch.rand(len(sample), device=sample.device) >= self.dropout
            self.pending = sample
            self.pending_stamp = torch.where(accept, tick, -1)
        if (tick - self.delay) % VISION_PERIOD == 0:
            new = (self.pending_stamp > self.stamp) & (self.pending_stamp + self.delay <= tick)
            self.image = torch.where(new[:, None, None, None], self.pending, self.image)
            self.stamp = torch.where(new, self.pending_stamp, self.stamp)
        return torch.where(self.stamp >= 0, (tick - self.stamp) * DT, -1.)


def local_xy(delta, yaw):
    x, y = delta.unbind(1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c*x + s*y, c*y - s*x), 1)


def with_course_heading(state, yaw_since_reset):
    """Append relative odometry, with zero corresponding to the start orientation."""
    return torch.cat((state, yaw_since_reset.sin()[:, None], (yaw_since_reset.cos() - 1.)[:, None]), 1)


def student_state(omega, gravity, height, q_rel, qd, last, goal, pose, previous, age):
    """pose=(x,y,yaw). previous is the last accepted visual update pose."""
    body = torch.cat((omega * .25, gravity, height[:, None], q_rel, qd * .05, last), 1)
    xy = local_xy(goal - pose[:, :2], pose[:, 2])
    distance = xy.norm(dim=1, keepdim=True)
    polar = torch.cat((distance, xy / distance.clamp_min(1e-6)), 1)
    step = local_xy(pose[:, :2] - previous[:, :2], previous[:, 2])
    turn = pose[:, 2] - previous[:, 2]
    return torch.cat((body, polar, step, torch.atan2(turn.sin(), turn.cos())[:, None], age[:, None]), 1)


def applied_action(raw, scale):
    """Mirror Posture-v2 waist PD limits after the common action clip."""
    action = raw.clamp(-6., 6.)
    twist, _ = limit_twist_roll(action[:, 12:14] * scale[..., 12:14])
    pitch = waist_target(action[:, 14:15] * scale[..., 14:15])
    return torch.cat((action[:, :12], twist / scale[..., 12:14],
                      pitch / scale[..., 14:15], action[:, 15:]), 1)


class Approach:
    """Latched braking. Never re-accelerate when drifting away after the stop."""

    def __init__(self, n, device, brake_at=.62):
        self.ticks = torch.zeros(n, dtype=torch.long, device=device)
        self.brake_at = brake_at

    def reset(self, ids):
        self.ticks[ids] = 0

    def advance(self, distance):
        self.ticks += ((self.ticks > 0) | (distance <= self.brake_at)).long()

    def commands(self):
        speed = .5 * (1. - self.ticks / 80.).clamp_min(0.)
        cmd = speed.new_zeros(len(speed), 5)
        cmd[:, 0] = speed
        cmd[:, 3] = torch.where(self.ticks < 80, .64, .635)
        return cmd


class StopMeter:
    """Require a full velocity window and 150 consecutive upright control ticks."""

    def __init__(self, n, device):
        self.window = torch.zeros(n, 10, 2, device=device)
        self.count = torch.zeros(n, device=device, dtype=torch.long)
        self.held = torch.zeros_like(self.count)
        self.completed = torch.zeros_like(self.count, dtype=torch.bool)
        self.cursor = 0

    def reset(self, ids):
        self.window[ids] = 0.
        self.count[ids] = 0
        self.held[ids] = 0
        self.completed[ids] = False

    def update(self, distance, velocity_xy, yaw_rate, upright, failed):
        self.window[:, self.cursor] = torch.stack((velocity_xy.norm(dim=1), yaw_rate.abs()), 1)
        self.cursor = (self.cursor + 1) % 10
        self.count += 1
        speed, spin = self.window.mean(1).unbind(1)
        stopped = ((self.count >= 10) & (distance <= GOAL_RADIUS) & upright & ~failed
                   & (speed <= .05) & (spin <= .10))
        self.held = torch.where(stopped, self.held + 1, 0)
        success = (self.held >= 150) & ~self.completed
        self.completed |= success
        return stopped, success
