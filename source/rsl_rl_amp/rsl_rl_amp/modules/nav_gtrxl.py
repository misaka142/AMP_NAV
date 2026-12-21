"""Causal one-token GTrXL, with explicit per-environment state and a fast proprioceptive path."""
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

from che_lab.core.x2_nav import STATE_DIM


class Memory(NamedTuple):
    cache: torch.Tensor    # [batch, layer, time, feature], oldest first
    length: torch.Tensor
    feature: torch.Tensor
    stamp: torch.Tensor   # last accepted capture tick, -1 on reset

    def detach(self):
        return Memory(*(x.detach() for x in self))

    def select(self, ids):
        return Memory(*(x[ids] for x in self))

    def reset(self, done):
        return Memory(self.cache.masked_fill(done[:, None, None, None], 0),
                      self.length.masked_fill(done, 0),
                      self.feature.masked_fill(done[:, None], 0),
                      self.stamp.masked_fill(done, -1))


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
        k, v = self.kv(seq).reshape(len(x), -1, 2, self.heads, self.dim).unbind(2)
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
                      length, empty(batch, self.width), length - 1)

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
                      torch.where(fresh, stamp, memory.stamp))

    def forward(self, obs, image, stamp, memory):
        if image is not None:
            memory = self.remember(obs, image, stamp, memory)
        features = torch.cat((obs, memory.feature), 1)
        return self.actor(features), self.critic(features).squeeze(-1), memory

    def distribution(self, mean):
        return torch.distributions.Normal(mean, self.log_std.clamp(-4., -.5).exp())
