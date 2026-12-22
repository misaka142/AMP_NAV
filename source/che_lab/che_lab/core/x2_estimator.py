"""Flat-ground X2 leg odometry. All inputs are available at the robot interface.

The task supplies a point in the initial heading frame. No world pose, embedded
simulator, contact sensor, true height, or obstacle geometry is required.
"""
import torch

from .embodiment import get_embodiment_spec
from .x2_nav import DT, student_state, with_course_heading


def _rot(axis, angle):
    c, s = angle.cos(), angle.sin()
    o, z = torch.ones_like(c), torch.zeros_like(s)
    rows = ((o,z,z, z,c,-s, z,s,c), (c,z,s, z,o,z, -s,z,c), (c,-s,z, s,c,z, z,z,o))
    return torch.stack(rows[axis], -1).reshape(*angle.shape, 3, 3)


class SensorState:
    """Causal 50 Hz batched frontend for the 103-input GoalVisualStudent.

    Assume the lowest sole points support the robot on level ground. Infer the
    translation from their displacement, blending feet in double support.
    Joint order and link offsets are from the X2 Ultra 29-DoF embodiment.
    """
    def __init__(self, n, device, forward_residual=(.0601, .2248)):
        # Two-coefficient ridge fit on held-out calibration trajectories. Refit
        # for real sole compliance using measured displacements before deployment.
        self.forward_residual = forward_residual
        self.pose = torch.zeros(n, 3, device=device)
        self.previous = torch.zeros_like(self.pose)
        self.ready = torch.zeros(n, dtype=torch.bool, device=device)
        self.rate = torch.zeros(n, device=device)
        self.default = self.pose.new_tensor(get_embodiment_spec("x2", 29).default_active_pos)
        offsets = self.pose.new_tensor([
            [0., .07135, 0.], [-.000575, .0657, 0.], [.000575, 0., -.13685],
            [-.00766, .000225, -.1831], [-.01, -.000124911, -.282], [-.00175, 0., 0.]])
        self.offsets = torch.stack((offsets, offsets * offsets.new_tensor([1., -1., 1.])), 1)
        self.sole = self.pose.new_tensor([
            [-.05, .05, -.068], [-.065, .025, -.068], [-.05, -.05, -.068],
            [-.065, -.025, -.068], [.11, .05, -.068], [.11, -.05, -.068],
            [-.02, -.06, -.068], [-.02, .06, -.068], [.07, -.06, -.068],
            [.07, .06, -.068], [.139, 0., -.066], [.128, 0., -.02]])
        self.feet = self.pose.new_zeros(n, 2 * len(self.sole), 3)

    def reset(self, ids):
        for buf in (self.pose, self.previous, self.feet, self.rate, self.ready):
            buf[ids] = 0

    def _feet(self, q, rotation):
        angles = q[:, :12].reshape(-1, 2, 6).unbind(2)
        R = rotation[:, None]
        pos = 0.
        for i, axis in enumerate((1, 0, 2, 1, 1, 0)):
            pos = pos + (R @ self.offsets[i, :, :, None]).squeeze(-1)
            R = R @ _rot(axis, angles[i])
        return (pos[:, :, None] + self.sole @ R.transpose(-1, -2)).flatten(1, 2)

    @torch.no_grad()
    def observe(self, gyro, gravity, q, qd, last, goal_start, age, fresh, noise=None):
        """gyro in rad/s and down vector in pelvis frame, canonical absolute q in rad.

        last is the previous normalized, limited command. fresh indicates a newly
        accepted depth frame. Keep one instance per batch and reset on each start.
        """
        if noise is not None:
            measured = torch.cat((gyro*.25, gravity, self.rate[:, None], q, qd*.05), 1)
            noise.state(measured)
            gyro, gravity, q, qd = measured[:, :3]*4., measured[:, 3:6], measured[:, 7:36], measured[:, 36:65]*20.
        gx, gy, gz = gravity.unbind(1)
        roll = torch.atan2(-gy, -gz)
        pitch = torch.atan2(gx, torch.sqrt(gy.square() + gz.square()))
        rate = (gyro[:, 1]*roll.sin() + gyro[:, 2]*roll.cos()) / pitch.cos().clamp_min(.3)
        yaw = self.pose[:, 2] + self.ready * (.5*DT) * (rate + self.rate)
        self.rate.copy_(rate)
        feet = self._feet(q, _rot(2, yaw) @ _rot(1, pitch) @ _rot(0, roll))
        # Midpoint heights select the same material point at both samples.
        weights = torch.softmax(-(feet[:, :, 2] + self.feet[:, :, 2]) / .004, dim=1)
        shift = (weights[:, :, None] * (self.feet[:, :, :2] - feet[:, :, :2])).sum(1)
        height = .005 - feet[:, :, 2].amin(1)
        direction = torch.stack((yaw.cos(), yaw.sin()), 1)
        low, high = self.forward_residual
        gain = low + (high-low) * ((.64-height)/.16).clamp(0., 1.)
        shift += direction * (gain * (shift*direction).sum(1))[:, None]
        self.pose[:, :2] += self.ready[:, None] * shift.clamp(-.08, .08)
        self.pose[:, 2] = yaw
        self.feet.copy_(feet)
        self.ready.fill_(True)
        obs = student_state(gyro, gravity, height, q-self.default, qd, last, goal_start,
                            self.pose, self.previous, age)
        self.previous = torch.where(fresh[:, None], self.pose, self.previous)
        return with_course_heading(obs, yaw)
