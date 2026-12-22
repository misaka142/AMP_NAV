"""Seeded sensor and actuator perturbations for simulation only. SI units."""
import numpy as np
import torch

from .x2_nav import CAMERA

PROFILES = {
    "field": dict(delay=2, dropout=.06, holes=.035, scale=1.),
    "stress": dict(delay=3, dropout=.14, holes=.08, scale=2.5),
}


class TransferNoise:
    """One virtual calibration per stream, fresh measurement noise on every sample."""
    def __init__(self, profile, n, device, seed):
        cfg = PROFILES[profile]
        self.delay, self.dropout, self.holes = cfg["delay"], cfg["dropout"], cfg["holes"]
        self.scale = cfg["scale"]
        self.rng = torch.Generator(device=device).manual_seed(int(seed) + 701)
        offsets = np.stack([np.random.default_rng(seed+i).uniform(-1, 1, 6) for i in range(n)])
        self.params = torch.tensor(offsets, dtype=torch.float32, device=device) * self.scale
        self.prev = torch.zeros(n, 29, device=device)
        # State stores omega * .25 and joint velocity * .05.
        self.std = self.params.new_tensor([.002]*3 + [.0015]*3 + [.001] + [.001]*29 + [.0015]*29)

    def reset(self, ids):
        self.prev[ids] = 0.

    def sample(self, x):
        return torch.randn(x.shape, generator=self.rng, device=x.device) * self.scale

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
