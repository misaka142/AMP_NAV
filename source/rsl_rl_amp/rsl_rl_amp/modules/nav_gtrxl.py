"""Causal one-token GTrXL, with explicit per-environment state and a fast proprioceptive path."""
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

from che_lab.core.x2_nav import CAMERA, STATE_DIM, ankle_brake, course_steering
from che_lab.core.x2_beam import BEAM_ID, LOW_HEIGHT, LOW_SPEED, beam_fraction, beam_view
from che_lab.core.x2_door import DOOR_ID, door_features, door_view


class Memory(NamedTuple):
    cache: torch.Tensor    # [batch, layer, time, feature], oldest first
    length: torch.Tensor
    feature: torch.Tensor
    stamp: torch.Tensor   # last accepted capture tick, -1 on reset
    landmark: torch.Tensor  # type, longitudinal offset, plus initial goal bearing for DoorStudent

    def detach(self):
        return Memory(*(x.detach() for x in self))

    def select(self, ids):
        return Memory(*(x[ids] for x in self))

    def reset(self, done):
        return Memory(self.cache.masked_fill(done[:, None, None, None], 0),
                      self.length.masked_fill(done, 0),
                      self.feature.masked_fill(done[:, None], 0),
                      self.stamp.masked_fill(done, -1),
                      self.landmark.masked_fill(done[:, None], 0.))


class Gate(nn.Module):
    """GRU residual with positive identity bias at initialization."""

    def __init__(self, width):
        super().__init__()
        self.source = nn.Linear(width, 3 * width, bias=False)
        self.update = nn.Linear(width, 3 * width, bias=False)
        self.bias = nn.Parameter(torch.full((width,), 2.))

    def forward(self, x, y):
        r, z, h = self.source(x).chunk(3, -1)
        a, b, c = self.update(y).chunk(3, -1)
        weight = torch.sigmoid(z + b - self.bias)
        return x + weight * (torch.tanh(c + torch.sigmoid(r + a) * h) - x)


class GatedLayer(nn.Module):
    def __init__(self, width, heads, history):
        super().__init__()
        self.heads = heads
        self.dim = width // heads
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.relative = nn.Parameter(torch.randn(heads, history + 1, self.dim) * .02)
        self.out = nn.Linear(width, width)
        self.attention_gate = Gate(width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 512), nn.ReLU(), nn.Linear(512, width))
        self.ff_gate = Gate(width)

    def forward(self, x, past, valid):
        # Only past and current keys exist. Right alignment gives the same relative
        # distance at the beginning of a rollout and after the cache fills up.
        seq = self.norm(torch.cat((past, x[:, None]), 1))
        q = self.query(seq[:, -1]).reshape(-1, self.heads, 1, self.dim)
        k, v = self.kv(seq).reshape(x.shape[0], -1, 2, self.heads, self.dim).unbind(2)
        scores = (q * (k.transpose(1, 2) + self.relative)).sum(-1) * (self.dim ** -.5)
        weights = torch.softmax(scores.masked_fill(~valid[:, None, :], -1e9), -1)
        y = (weights.unsqueeze(-1) * v.transpose(1, 2)).sum(2).flatten(1)
        x = self.attention_gate(x, F.relu(self.out(y)))
        return self.ff_gate(x, F.relu(self.ff(x)))


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(),
                         nn.Linear(256, 128), nn.ELU(), nn.Linear(128, outputs))


class NavGTrXL(nn.Module):
    history = 32
    width = 128

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 16, 5, 2, 2), nn.ELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ELU(),
            nn.Conv2d(32, 32, 3, 2, 1), nn.ELU(), nn.Flatten(), nn.Linear(32 * 6 * 8, 128))
        self.fuse = nn.Linear(128 + STATE_DIM, self.width)
        self.layers = nn.ModuleList([GatedLayer(self.width, 4, self.history) for _ in range(2)])
        self.register_buffer("lags", torch.arange(self.history, -1, -1))
        self.actor = mlp(STATE_DIM + self.width, 29)
        self.critic = mlp(STATE_DIM + self.width, 1)
        self.log_std = nn.Parameter(torch.full((29,), -2.5))

    def initial(self, batch):
        empty = self.log_std.new_zeros
        length = self.lags.new_zeros(batch)
        return Memory(empty(batch, len(self.layers), self.history, self.width),
                      length, empty(batch, self.width), length - 1, empty(batch, 2))

    @torch.no_grad()
    def warm_start(self, teacher):
        # Transplant the shared body feedback. Fold a nominal upright pose into
        # the bias. Goal, odometry and visual weights remain trainable.
        self.actor[2:].load_state_dict(teacher[2:].state_dict())
        dst, src = self.actor[0], teacher[0]
        dst.weight.mul_(.01)
        dst.weight[:, :7] = src.weight[:, :7]
        dst.weight[:, 7:94] = src.weight[:, 14:101]
        dst.weight[:, 6] += 10. * src.weight[:, 101]
        dst.bias.copy_(src.bias + .64 * src.weight[:, 10] + src.weight[:, 11] - 6.4 * src.weight[:, 101])
        dst.weight[:, 94] = src.weight[:, 7] / 6.

    def remember(self, obs, image, stamp, memory):
        fresh = stamp > memory.stamp
        valid = self.lags[None] <= memory.length[:, None]
        x = self.fuse(torch.cat((obs, self.encoder(image)), 1))
        caches = []
        for i, layer in enumerate(self.layers):
            past = memory.cache[:, i]
            caches.append(torch.cat((past[:, 1:], x[:, None]), 1))
            x = layer(x, past, valid)
        return Memory(torch.where(fresh[:, None, None, None], torch.stack(caches, 1), memory.cache),
                      (memory.length + fresh.long()).clamp_max(self.history),
                      torch.where(fresh[:, None], x, memory.feature),
                      torch.where(fresh, stamp, memory.stamp), memory.landmark)

    def forward(self, obs, image, stamp, memory):
        obs = obs[:, :STATE_DIM]
        if image is not None:
            memory = self.remember(obs, image, stamp, memory)
        features = torch.cat((obs, memory.feature), 1)
        return self.actor(features), self.critic(features).squeeze(-1), memory

    def distribution(self, mean):
        return torch.distributions.Normal(mean, self.log_std.clamp(-4., -.5).exp())


class WalkStopStudent(NavGTrXL):
    """Transfer balance feedback once, learn the goal response from successful straight approaches."""

    def __init__(self):
        super().__init__()
        # Triangular basis functions on longitudinal remaining distance. Positive
        # and negative distances must be distinct after passing the target.
        self.register_buffer("centers", torch.linspace(-.15, .75, 19))
        self.actor = mlp(94 + 2 + len(self.centers), 29).requires_grad_(False)
        self.adaptation = nn.Linear(STATE_DIM + self.width, 256, bias=False)
        nn.init.zeros_(self.adaptation.weight)

    def basis(self, obs):
        remaining = (obs[..., 94] * obs[..., 95]).clamp(-.15, .75)
        return (1 - (remaining[..., None] - self.centers).abs() / .05).clamp_min(0.)

    @torch.no_grad()
    def fit_course(self, teacher, states, commands, lengths):
        # Offline least squares on accepted labels. Fold speed and height into
        # the first layer so that there are no teacher commands at inference.
        valid = torch.arange(len(states), device=states.device)[:, None] < lengths
        design = self.basis(states[valid])
        labels = commands[valid][:, [0, 3]]
        if not len(labels) or not torch.isfinite(labels).all():
            raise ValueError("Expected finite command labels from accepted trajectories")
        fit = torch.linalg.lstsq(design.cpu().double(), labels.cpu().double(), driver="gelsd").solution
        fit = fit.to(design).clamp(labels.amin(0), labels.amax(0))
        speed, height = fit.T
        self.actor[2:].load_state_dict(teacher[2:].state_dict())
        dst, src = self.actor[0], teacher[0]
        w = src.weight
        dst.weight[:, :7] = w[:, :7]
        dst.weight[:, 7:94] = w[:, 14:101]
        dst.weight[:, 94:96] = w[:, 102:104]
        dst.weight[:, 6] += 10. * w[:, 101]
        dst.weight[:, 96:] = (w[:, 7:8] * speed +
                              (w[:, 10:11] - 10. * w[:, 101:102]) * (height - .64))
        dst.bias.copy_(src.bias + .64 * w[:, 10] + w[:, 11] - 6.4 * w[:, 101])

    def forward(self, obs, image, stamp, memory):
        state = obs[:, :STATE_DIM]
        if image is not None:
            memory = self.remember(state, image, stamp, memory)
        fast = torch.cat((obs[:, :94], obs[:, STATE_DIM:], self.basis(state)), dim=1)
        fused = torch.cat((state, memory.feature), 1)
        hidden = self.actor[0](fast) + .02 * self.adaptation(fused)
        # The initially random value head must not rewrite the distilled memory.
        return self.actor[1:](hidden), self.critic(fused.detach()).squeeze(-1), memory


class CourseStudent(WalkStopStudent):
    """Upright curriculum. Geometric visual steering prior plus a trainable GTrXL residual."""

    def __init__(self, wide_right=True, early_return=False):
        super().__init__()
        self.register_buffer("steering", torch.zeros(256, 2))
        # Older checkpoints use equal margins. Keep them reproducible.
        self.register_buffer("right_margin", torch.tensor(.42 if wide_right else 0.), persistent=wide_right)
        self.register_buffer("return_window", torch.tensor([.67, .72] if early_return else [.90, .60]),
                             persistent=early_return)
        ankles = torch.zeros(29)
        ankles[[4, 10]] = 1. / .25  # X2 active action scale
        self.register_buffer("ankles", ankles)
        self.register_buffer("columns", torch.arange(16, 48).float() - CAMERA.cx)

    @classmethod
    @torch.no_grad()
    def transfer(cls, base, teacher):
        if type(base) is not WalkStopStudent:
            raise ValueError("Start the course from a distilled WalkStopStudent")
        model = cls().to(base.log_std.device)
        model.load_state_dict({**model.state_dict(), **base.state_dict()})
        model.steering.copy_(teacher[0].weight[:, 8:10])
        return model

    def observe_post(self, image, stamp, memory, front):
        # The single upright post is visible near the top of the initial field of view.
        # Restrict acquisition to the first four fresh frames before the robot turns.
        z = image[:, 0, 4:10, 16:48] * CAMERA.far
        mask = (image[:, 1, 4:10, 16:48] > .5) & (z > .75) & (z < 2.05)
        count = mask.sum((1, 2))
        signed = (mask * self.columns).sum((1, 2))
        side = torch.where(signed < 0, -1., 1.)
        # Nominal pitch projection for the upper six rows, plus camera and half-post offsets.
        distance = 1.11 * (mask * z).sum((1, 2)) / count.clamp_min(1) + .22
        estimate = torch.stack((side, front - distance), 1)
        accept = ((stamp > memory.stamp) & (memory.length < 4)
                  & (memory.landmark[:, 0] == 0) & (count >= 15))
        return torch.where(accept[:, None], estimate, memory.landmark)

    def observe_landmark(self, obs, image, stamp, memory, front):
        prior = memory._replace(landmark=memory.landmark[:, :2])
        landmark = self.observe_post(image, stamp, prior, front)
        if hasattr(self, "door_projection"):
            landmark = self.observe_door(obs, image, stamp, memory, landmark)
        return landmark

    def forward(self, obs, image, stamp, memory):
        state = obs[:, :STATE_DIM]
        dx, dy = (obs[:, 94:95] * obs[:, 95:97]).unbind(1)
        sn, cs = obs[:, 101], 1. + obs[:, 102]
        front = cs * dx - sn * dy
        if image is not None:
            landmark = self.observe_landmark(obs, image, stamp, memory, front)
            memory = self.remember(state, image, stamp, memory)._replace(landmark=landmark)
        kind, offset = memory.landmark[:, :2].unbind(1)
        robust = hasattr(self, "post_lead")
        if robust:
            yaw = torch.atan2(sn, cs) - memory.landmark[:, 2]
            sn, cs = yaw.sin(), yaw.cos()
            front = cs * dx - sn * dy
        side = torch.where(kind.abs() == 1., kind, 0.)
        # Keep lateral clearance until the pelvis passes the observed face. Then
        # blend back towards the actual goal over 0.6 m of odometry.
        end, width = self.return_window.unbind()
        bypass = side * ((front - offset + end) / width).clamp(0., 1.)
        lead = self.post_lead if robust else .85
        forward = front - (offset - lead).clamp_min(0.) * bypass.abs()
        cross = sn * dx + cs * dy + .90 * bypass + self.right_margin * bypass.clamp_max(0.)
        if robust:
            forward = forward.clamp_max(2.9)
        x, y = cs * forward + sn * cross, cs * cross - sn * forward
        lateral, turn = course_steering(x, y, sn)
        if robust:
            # Re-centre after a detour using cross-track displacement, not body-frame goal y.
            center = ((front - .85)/.9).clamp(0., 1.) * (1. - bypass.abs())
            lateral = torch.lerp(lateral, (.36 * cross).clamp(-.14, .14), center)
        heading = torch.stack((-.25 * turn, torch.zeros_like(turn)), 1)
        if hasattr(self, "duck_projection"):
            # Front is reconstructed from the goal and odometry, offset from depth.
            blend = beam_fraction(front - offset) * (kind == BEAM_ID).float()
            heading = torch.lerp(heading, torch.stack((sn, cs-1.), 1), blend[:, None])
            turn = turn * (1. - blend)
            lateral = torch.lerp(lateral, ((sn * dx + cs * dy) * .24).clamp(-.06, .06), blend)
        fast = torch.cat((obs[:, :94], heading, self.basis(state)), 1)
        fused = torch.cat((state, memory.feature), 1)
        steer = F.linear(torch.stack((lateral, 1.1 * turn), 1), self.steering)
        hidden = self.actor[0](fast) + steer
        if hasattr(self, "duck_projection"):
            crouch = (.64 - (.64 - LOW_HEIGHT) * blend <= .52).float()
            hidden = hidden + F.linear(torch.stack((blend, crouch), 1), self.duck_projection)
        stale = ((state[:, 100] < 0.) | (state[:, 100] > .45)) if robust else None
        brake = ankle_brake(state, stale)[:, None]
        if hasattr(self, "door_projection"):
            if not robust:
                yaw = torch.atan2(sn, cs) - memory.landmark[:, 2]
            remaining = yaw.cos() * dx - yaw.sin() * dy - offset
            lateral = -(yaw.sin() * dx + yaw.cos() * dy)
            if robust:
                # Ignore sub-pixel offsets near the goal line.
                shift = memory.landmark[:, 3]
                lateral = lateral - torch.where(shift.abs() < .024, 0., shift)
            fraction, features = door_features(remaining, lateral, yaw)
            # Return to the normal walk and brake response only after facing forward.
            active = ((remaining + 2.05) / .40).clamp(0., 1.) * (kind == DOOR_ID).float()
            body = F.linear(obs[:, :94], self.actor[0].weight[:, :94], self.actor[0].bias)
            hidden = torch.lerp(hidden, body + F.linear(features, self.door_projection), active[:, None])
            moving = active if not robust else active * (~stale).float()
            brake = brake * (1. - moving[:, None])
        if robust:
            # Reuse the learned standing response if the stream stops.
            standing = torch.cat((obs[:, :94], torch.zeros_like(heading),
                                  self.basis(torch.zeros_like(state))), 1)
            hidden = torch.where(stale[:, None], self.actor[0](standing), hidden)
        action = self.actor[1:](hidden + .02 * self.adaptation(fused)) + brake * self.ankles
        if hasattr(self, "door_projection"):
            action = self.tuck(action, (fraction * active)[:, None])
        return action, self.critic(fused.detach()).squeeze(-1), memory


class BeamStudent(CourseStudent):
    """Keep the existing walk/turn/brake response and transfer the teacher's crouch feedback."""

    def __init__(self):
        super().__init__(wide_right=True, early_return=True)
        self.register_buffer("duck_projection", torch.zeros(256, 2))

    @classmethod
    @torch.no_grad()
    def transfer(cls, base, teacher):
        if type(base) is not CourseStudent or not base.right_margin.item():
            raise ValueError("Beam training requires a wide-margin CourseStudent")
        net = cls().to(base.log_std.device)
        net.load_state_dict({**net.state_dict(), **base.state_dict()})
        w = teacher[0].weight
        net.duck_projection[:, 0] = ((LOW_SPEED - .50) * w[:, 7] +
                                      (LOW_HEIGHT - .64) * (w[:, 10] - 10. * w[:, 101]))
        net.duck_projection[:, 1] = w[:, 12] - w[:, 11]
        return net

    def observe_post(self, image, stamp, memory, front):
        prior = super().observe_post(image, stamp, memory, front)
        found, distance = beam_view(image)
        fresh = (stamp > memory.stamp) & (memory.length < 4) & (memory.landmark[:, 0] == 0.)
        proposal = torch.stack((torch.full_like(front, BEAM_ID), front - distance), 1)
        return torch.where((found & fresh)[:, None], proposal, prior)


class DoorStudent(BeamStudent):
    """Single actor with a depth-anchored sidestep on a straight approach to a centred doorway."""

    def __init__(self):
        super().__init__()
        self.register_buffer("door_projection", torch.zeros(256, 6))

    def initial(self, batch):
        mem = super().initial(batch)
        return mem._replace(landmark=self.log_std.new_zeros(batch, 3))

    @classmethod
    @torch.no_grad()
    def transfer(cls, base, teacher):
        if not isinstance(base, BeamStudent):
            raise ValueError("Door training starts from a BeamStudent checkpoint")
        net = cls().to(base.log_std.device)
        net.load_state_dict({**net.state_dict(), **base.state_dict()})
        w = teacher[0].weight
        net.door_projection.copy_(torch.cat((w[:, 7:10], w[:, 13:14] - w[:, 11:12], w[:, 102:104]), 1))
        return net

    @staticmethod
    def observe_door(obs, image, stamp, memory, prior):
        found, distance = door_view(image)
        accept = (found & (stamp > memory.stamp) & (memory.length < 4) & (memory.landmark[:, 0] == 0))
        # Store the initial approach axis in reset-relative coordinates, even on an angled start.
        axis = torch.atan2(obs[:, 101], 1. + obs[:, 102]) + torch.atan2(obs[:, 96], obs[:, 95])
        proposal = torch.stack((torch.full_like(distance, DOOR_ID), obs[:, 94] - distance, axis), 1)
        return torch.where(accept[:, None], proposal, torch.cat((prior, memory.landmark[:, 2:]), 1))

    @staticmethod
    def tuck(action, amount):
        # Targets in normalized coordinates, relative to shoulder +0.15 and elbow -0.85 rad.
        arms = action[:, 15:].reshape(-1, 2, 7)
        t = amount[:, None]
        arms = torch.cat((torch.lerp(arms[:, :, :1], torch.full_like(arms[:, :, :1], .17 / .25), t),
                          arms[:, :, 1:3],
                          torch.lerp(arms[:, :, 3:4], torch.full_like(arms[:, :, 3:4], .53 / .25), t),
                          arms[:, :, 4:]), 2)
        return torch.cat((action[:, :14], action[:, 14:15] + .80 * amount, arms.flatten(1)), 1)


class CorridorStudent(DoorStudent):
    """Reacquire geometry from fresh depth without resetting the gait or GTrXL."""

    def __init__(self):
        super().__init__()
        self.register_buffer("release", torch.tensor([.75, .95, 2.05]))

    @classmethod
    def transfer(cls, base, teacher=None):
        net = cls().to(base.log_std.device)
        net.load_state_dict({**base.state_dict(), "release": net.release})
        return net

    def observe_landmark(self, obs, image, stamp, memory, front):
        # Preserve the initial goal line even after crouching, turning and moving laterally.
        kind, offset, axis = memory.landmark.unbind(1)
        sn, cs = obs[:, 101], 1. + obs[:, 102]
        bearing = torch.atan2(sn, cs) + torch.atan2(obs[:, 96], obs[:, 95])
        axis = torch.where(memory.length == 0, bearing, axis)
        post_end, beam_end, door_end = self.release.unbind()
        end = torch.where(kind == DOOR_ID, door_end, torch.where(kind == BEAM_ID, beam_end, post_end))
        free = (kind == 0) | (front < offset - end)
        beam, beam_range = beam_view(image)
        door, door_range = door_view(image)
        z = image[:, 0, 4:12, 16:48] * CAMERA.far
        mask = (image[:, 1, 4:12, 16:48] > .5) & (z > .9) & (z < 1.85)
        count = mask.sum((1, 2))
        narrow = (count >= 24) & (count < 95)
        distance = 1.09 * (mask * z).sum((1, 2)) / count.clamp_min(1) + .22
        col = (mask * self.columns).sum((1, 2)) / count.clamp_min(1)
        # Project the post back onto the travel axis after turning out of the door.
        yaw = torch.atan2(sn, cs) - axis
        sn, cs = yaw.sin(), yaw.cos()
        y = -obs[:, 94] * (sn * obs[:, 95] + cs * obs[:, 96])
        post_y = y + sn * distance - cs * col * (distance - .22) / (1.09 * CAMERA.fx)
        side = torch.where(post_y > 0, -1., 1.)
        label = torch.where(door, DOOR_ID, torch.where(beam, BEAM_ID, torch.where(narrow, side, 0.)))
        depth = torch.where(door, door_range, torch.where(beam, beam_range, distance))
        along = obs[:, 94] * (cs * obs[:, 95] - sn * obs[:, 96])
        candidate = torch.stack((label, torch.where(label != 0, along-depth, 0.), axis), 1)
        fresh = (stamp > memory.stamp) & free
        return torch.where(fresh[:, None], candidate, memory.landmark)


class RobustStudent(CorridorStudent):
    """Estimate the jamb centre in the goal frame, including lateral displacement."""

    def __init__(self):
        super().__init__()
        self.register_buffer("post_lead", torch.tensor(.54))

    @classmethod
    def transfer(cls, base, teacher=None):
        net = cls().to(base.log_std.device)
        net.load_state_dict({**base.state_dict(), "post_lead": net.post_lead})
        net.right_margin.fill_(.64)
        return net

    def initial(self, batch):
        return super().initial(batch)._replace(landmark=self.log_std.new_zeros(batch, 4))

    def observe_landmark(self, obs, image, stamp, memory, front):
        old = memory.landmark
        prior = super().observe_landmark(obs, image, stamp, memory._replace(landmark=old[:, :3]), front)
        label, offset, axis = prior.unbind(1)
        yaw = torch.atan2(obs[:, 101], 1. + obs[:, 102]) - axis
        sn, cs = yaw.sin(), yaw.cos()
        dx, dy = (obs[:, 94:95] * obs[:, 95:97]).unbind(1)
        along, y = cs*dx - sn*dy, -(sn*dx + cs*dy)
        z = image[:, 0, 6:14, 16:48] * CAMERA.far
        valid = (z > 1.42) & (z < 2.62)
        wall = valid.sum(1) >= 4
        gap = ~wall & (self.columns.abs() < 12)
        size = gap.sum(1)
        center = (gap * self.columns).sum(1) / size.clamp_min(1)
        depth = (z*valid).sum((1,2)) / valid.sum((1,2)).clamp_min(1)
        face = 1.09*depth + .078
        both = (wall[:, :4].sum(1) >= 3) & (wall[:, -4:].sum(1) >= 3)
        # A beam seen obliquely may only occupy part of the top rows.
        lower = image[:, 0, 16:21] * CAMERA.far
        supports = ((lower > .8) & (lower < 2.95)).sum((1,2))
        opening = both & (size >= 4) & (size <= 11) & (supports > 60)
        shift = y + sn*face - cs*(center*depth/CAMERA.fx + .011)
        free = (old[:,0] == 0) | (label != old[:,0])
        visible, distance = beam_view(image, min_columns=18)
        overhead = free & (stamp > memory.stamp) & (supports < 12)
        label = torch.where(overhead, visible.float()*BEAM_ID, label)
        offset = torch.where(overhead & visible, along-distance, offset)
        # Once side-stepping, the nearer jamb hides the far edge of the gap.
        update = (stamp > memory.stamp) & opening & (free | ((label == DOOR_ID) & (yaw.abs() < .10)))
        refine = (old[:,0] == DOOR_ID) & ~free
        target = torch.where(refine, torch.lerp(old[:,3], shift, .26), shift)
        center_y = torch.where(update, target.clamp(-.14, .14), old[:,3])
        new = update & ~refine
        return torch.stack((torch.where(new, DOOR_ID, label),
                            torch.where(new, along - cs*face - .24, offset), axis, center_y), 1)


def navigation_model(saved=None):
    if saved is not None and "post_lead" in saved["model"]:
        return RobustStudent()
    if saved is not None and "release" in saved["model"]:
        return CorridorStudent()
    if saved is not None and "door_projection" in saved["model"]:
        return DoorStudent()
    if saved is not None and "duck_projection" in saved["model"]:
        return BeamStudent()
    if saved is not None and "steering" in saved["model"]:
        return CourseStudent(wide_right="right_margin" in saved["model"],
                             early_return="return_window" in saved["model"])
    if saved is not None and "centers" not in saved["model"]:
        return NavGTrXL()
    return WalkStopStudent()
