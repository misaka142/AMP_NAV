"""X2 doorway: depth acquisition, odometry-based turn profile and simulation scoring."""
import math

import torch

from .x2_beam import LOOK_UP
from .x2_nav import CAMERA

DOOR_ID = 3.
DOOR_WIDTH = .44
DOOR_THICKNESS = .48
DOOR_SECONDS = 28.
WALL_SPAN = 1.5
WALL_HEIGHT = 1.7


def door_view(image):
    """Estimate the front face from the two jambs in a padded axial-depth frame."""
    z = image[:, 0, 6:14] * CAMERA.far
    valid = (image[:, 1, 6:14] > .5) & (z > 1.55) & (z < 2.65)
    col = torch.arange(64, device=z.device) - CAMERA.cx
    wall = valid.sum(1) >= 6
    left = (wall & (col > -20) & (col < -7)).sum(1)
    right = (wall & (col < 20) & (col > 7)).sum(1)
    opening = (~wall & (col.abs() < 7)).sum(1)
    found = (left >= 9) & (right >= 9) & (opening >= 4) & (opening <= 9)
    pitch = CAMERA.pitch + LOOK_UP
    row = torch.arange(2, 10, device=z.device, dtype=z.dtype)
    project = math.cos(pitch) + math.sin(pitch) * (CAMERA.cy - row) / CAMERA.fy
    sides = valid & (col.abs() > 7) & (col.abs() < 20)
    face = (sides * z * project[None, :, None]).sum((1, 2)) / sides.sum((1, 2)).clamp_min(1)
    # Camera forward offset from pelvis and nominal half-thickness, in metres.
    return found, face + .078 + DOOR_THICKNESS / 2


def side_fraction(remaining):
    enter = (2.25 - remaining) / .80
    leave = (remaining + 1.65) / .86
    return torch.minimum(enter, leave).clamp(0., 1.)


def door_features(remaining, lateral, yaw):
    """Body-frame motion and posture features. Lateral is signed displacement from the goal line."""
    b = side_fraction(remaining)
    error = yaw + b * (math.pi / 2 - .07)
    error = torch.atan2(error.sin(), error.cos())
    vx = .34 * (b * (math.pi / 2)).cos() + b * (2.8 * lateral - .075).clamp(-.15, .15)
    vy = .40 * (b * (math.pi / 2)).sin() - (1 - b) * (1.2 * lateral).clamp(-.18, .18)
    yaw_rate = (-1.4 * error).clamp(-.65, .65)
    delta = error.clamp(-.35, .35)
    return b, torch.stack((vx, vy, yaw_rate, (b >= .65).float(), delta.sin(), delta.cos() - 1.), 1)


def door_progress(entered, dx, y, rear, yaw, thickness, width=DOOR_WIDTH):
    """Score passage at the centre plane, then require every link origin beyond the wall."""
    entered = entered | ((dx.abs() < .06) & (y.abs() < width / 2) & (yaw.sin().abs() > .94))
    clear = entered & (rear > thickness / 2 + .20)
    return entered, clear, clear & (yaw.cos() > math.cos(math.radians(30)))
