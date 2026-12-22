"""Straight approach to a four-legged table. All dimensions in metres."""
import math

import torch

from .x2_beam import HEAD_RADIUS, LOOK_UP
from .x2_nav import CAMERA

TABLE_ID = 4.
TABLE_SECONDS = 55.
LEG = .08
TOP = .06
TOP_WIDTH = 1.44
# Operating envelope for this crouch, not estimates of the robot's physical limits.
BOTTOM_RANGE = (1.12, 1.22)
LENGTH_RANGE = (.60, 1.20)
WIDTH_RANGE = (.90, 1.24)


def check_table(bottom, length, width):
    for name, value, (low, high) in (("bottom", bottom, BOTTOM_RANGE),
                                     ("length", length, LENGTH_RANGE),
                                     ("width", width, WIDTH_RANGE)):
        if value is not None and not low <= value <= high:
            raise ValueError(f"Table {name} outside [{low}, {high}] m. Do not attempt this passage.")


def table_view(image):
    """Detect a thin top with a clear central opening and two narrow front supports."""
    z = image[:, 0, 4:22] * CAMERA.far
    near = (image[:, 1, 4:22] > .5) & (z > .85) & (z < 1.85)
    # One row may be all that is visible of the front edge at 64 x 40.
    band = near[:, :10, 22:42].sum(2) >= 14
    legs = near[:, 10:17, 12:52].sum(1) >= 4
    left, right = legs[:, :16].sum(1), legs[:, -16:].sum(1)
    pair = (left >= 1) & (left <= 5) & (right >= 1) & (right <= 5)
    found = pair & ~legs[:, 16:24].any(1) & band.any(1) & (band.sum(1) <= 4)
    row = torch.arange(10, device=z.device, dtype=z.dtype)
    pitch = CAMERA.pitch + LOOK_UP
    factor = math.cos(pitch) + math.sin(pitch) * (CAMERA.cy - row) / CAMERA.fy
    selected = near[:, :10, 22:42] & band[:, :, None]
    face = (selected * z[:, :10, 22:42] * factor[None, :, None]).sum((1, 2))
    return found, face / selected.sum((1, 2)).clamp_min(1) + .05


def table_fraction(to_front):
    """Keep low through the longest admitted span even when the far legs disappear."""
    enter = (1.10 - to_front) / .50
    leave = (to_front + LENGTH_RANGE[1] + .72) / .40
    return torch.minimum(enter, leave).clamp(0., 1.)


def table_panels(layout):
    """Fixed-size overlapping kinematic boxes for batched PhysX scenes.

    The two halves slide along x and the leg sections telescope vertically.
    This keeps the outer faces at each environment's sampled dimensions.
    """
    front, bottom, length, width = layout[:, 3:].unbind(1)
    half = LENGTH_RANGE[1] / 2
    section = BOTTOM_RANGE[1] / 2
    for end, edge, sign in (("Front", front, 1), ("Rear", front + length, -1)):
        top = torch.stack((edge + sign*half/2, torch.zeros_like(front), bottom + TOP/2), 1)
        yield "Top" + end, (half, TOP_WIDTH, TOP), top
        for side, y in (("Left", 1), ("Right", -1)):
            x = edge + sign*LEG/2
            # Leave a small gap at the ground to avoid sensing floor contact as a hit.
            for part, z in (("Upper", bottom - section/2), ("Lower", torch.full_like(front, section/2+.005))):
                xyz = torch.stack((x, y*(width+LEG)/2, z), 1)
                yield end + side + part, (LEG, LEG, section), xyz


class TableMeter:
    """Check both ends between the legs, full exit, and continuous low posture."""
    def __init__(self, layout):
        self.layout = layout
        self.stage = torch.zeros(len(layout), device=layout.device, dtype=torch.long)
        self.early = torch.zeros_like(self.stage, dtype=torch.bool)

    def reset(self, ids):
        self.stage[ids] = 0
        self.early[ids] = False

    def step(self, base, head, rear):
        front, bottom, length, width = self.layout[:, 3:].unbind(1)
        x, y, z = head.unbind(1)
        end = front + length
        gap = bottom - z - HEAD_RADIUS
        overlap = (x >= front - HEAD_RADIUS) & (x <= end + HEAD_RADIUS)
        self.gap = torch.where(overlap, gap, float("inf"))
        low = (base[:, 2] <= .52) & (gap > 0.) & (y.abs() + HEAD_RADIUS < width / 2)
        self.early |= ((self.stage > 0) & (self.stage < 3) & overlap & ~low)
        entry = (x >= front) & (x <= front + LEG) & low
        exit_ = (x >= end - LEG) & (x <= end) & low
        for i, check in enumerate((entry, exit_, rear > end + .20)):
            self.stage += ((self.stage == i) & check).long()
        return (self.stage == 3) & ~self.early
