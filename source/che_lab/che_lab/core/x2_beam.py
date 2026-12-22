"""Single overhead beam. Geometry and teacher inputs stay outside the deployed actor."""
import math

import torch

from .x2_nav import CAMERA

BEAM_SIZE = (.28, 2.4, .28)
HEAD_RADIUS = .105  # bounds the X2 Ultra head mesh (maximum vertex radius 0.1023 m)
LOOK_UP = -.30
BEAM_SECONDS = 20.
LOW_HEIGHT = .47
LOW_SPEED = .34
BEAM_ID = 2.


def crouch_recovery(state):
    """Bilateral hip pitch correction (rad) for excessive forward rotation."""
    # Projected gravity x is the tilt sine. Gyro channels are scaled by 1/4.
    tilt = state[:, 3]
    predicted = tilt + .05 * 4. * state[:, 1]
    gate = ((tilt - .25) / .04).clamp(0., 1.)
    return gate * (.65 * (predicted - .29)).clamp(0., .12)


def beam_fraction(remaining):
    """Distance ramps relative to beam centre, including clearance for trailing limbs."""
    enter = (1.24 - remaining) / .50
    leave = (remaining + .86) / .40
    return torch.minimum(enter, leave).clamp(0., 1.)


def beam_view(image, min_columns=36):
    """Find a wide overhead band ending above the lower field, in the raised-head view."""
    z = image[:, 0, 4:20] * CAMERA.far
    near = (image[:, 1, 4:20] > .5) & (z > .75) & (z < 2.05)
    wide = near.sum(2) >= min_columns
    found = ((wide[:, :9] & wide[:, 1:10]).any(1) & ~wide[:, 12:].any(1))
    selected = near[:, :10] & wide[:, :10, None]
    # Convert axial depth to horizontal distance for the initial level torso.
    row = torch.arange(10, device=z.device, dtype=z.dtype)
    pitch = CAMERA.pitch + LOOK_UP
    factor = math.cos(pitch) + math.sin(pitch) * (CAMERA.cy - row) / CAMERA.fy
    face = (selected * z[:, :10] * factor[None, :, None]).sum((1, 2)) / selected.sum((1, 2)).clamp_min(1)
    return found, face + .05 + BEAM_SIZE[0] / 2.


def beam_progress(entered, head_xyz, center, bottom, rear_x, pelvis):
    """Require a low head within the span, then exit of every link origin plus margin."""
    x, y, z = head_xyz.unbind(1)
    inside = ((x - center).abs() <= BEAM_SIZE[0] / 2.) & (y.abs() < BEAM_SIZE[1] / 2. - HEAD_RADIUS)
    gap = bottom - z - HEAD_RADIUS
    entered = entered | (inside & (gap > 0.) & (pelvis <= .52))
    cleared = entered & (rear_x > center + BEAM_SIZE[0] / 2. + .20)
    across = (x - center).abs() <= BEAM_SIZE[0] / 2. + HEAD_RADIUS
    return entered, cleared, torch.where(across, gap, float("inf"))


def beam_commands(base, remaining, lateral):
    """Geometry-labelled supervision for the pinned teacher only."""
    r = beam_fraction(remaining)
    out = base.clone()
    out[:, 0] -= (.50 - LOW_SPEED) * r
    out[:, 1] = (-.35 * lateral).clamp(-.10, .10) * (out[:, 0] / .5)
    out[:, 3] -= (.64 - LOW_HEIGHT) * r
    out[:, 4] = (out[:, 3] <= .52).float()
    return out
