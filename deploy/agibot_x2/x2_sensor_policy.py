"""Read-only X2 sensor adapter for the end-to-end ONNX policy. No motor I/O."""
from numbers import Integral

import torch

from che_lab.core.x2_estimator import SensorState
from che_lab.core.x2_nav import DT, depth_channels


def _vector(x, n):
    v = torch.as_tensor(x, dtype=torch.float32, device="cpu")
    if v.shape != (n,) or not v.isfinite().all():
        raise ValueError(f"Expected {n} finite values")
    return v[None]


class SensorPackets:
    """Create one instance per episode and reset the ONNX cache at the same time.

    Goal is in metres in the initial horizontal pelvis frame. Align readings to
    a common 50 Hz tick. Supply newly delivered 40x64 axial depth in metres
    (invalid pixels zero), resampled to the trained intrinsics before this call.
    """
    def __init__(self, goal_start):
        self.estimator = SensorState(1, "cpu")
        self.goal = _vector(goal_start, 2).clone()
        self.image = torch.zeros(1, 2, 48, 64)
        self.stamp = -1
        self.tick = -1

    @torch.no_grad()
    def step(self, tick, gyro, down, q, dq, last, *, depth=None, capture_tick=None):
        """Return state, image and capture stamp. Use normalized last command.

        Pelvis-frame gyro in rad/s, down unit vector, 29 absolute encoder angles
        in rad and velocities in rad/s in canonical X2 order. The caller must
        reject stale sensor readings before packet construction.
        """
        if not isinstance(tick, Integral) or tick != self.tick + 1:
            raise ValueError("Expected consecutive 50 Hz ticks starting at zero")
        w, g = _vector(gyro, 3), _vector(down, 3)
        if not .95 < g.norm() < 1.05:
            raise ValueError("Expected a normalized gravity vector")
        joints, velocities, previous = (_vector(x, 29) for x in (q, dq, last))
        fresh = depth is not None
        if fresh:
            if not isinstance(capture_tick, Integral) or not self.stamp < capture_tick <= tick:
                raise ValueError("Depth stamp must advance and not be in the future")
            image = depth_channels(torch.as_tensor(depth, dtype=torch.float32, device="cpu")[None])
            self.stamp, self.image = int(capture_tick), image
        elif capture_tick is not None:
            raise ValueError("Missing frame for capture tick")
        age = (tick-self.stamp)*DT if self.stamp >= 0 else -1.
        state = self.estimator.observe(w, g, joints, velocities, previous, self.goal,
                                       torch.tensor([age]), torch.tensor([fresh]))
        self.tick = tick
        return state, self.image, torch.tensor([self.stamp], dtype=torch.long)
