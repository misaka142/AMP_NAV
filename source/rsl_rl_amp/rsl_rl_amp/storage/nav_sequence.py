"""Time-major navigation rollouts. Only visual delivery slots allocate image storage."""
from dataclasses import dataclass

import torch

from che_lab.core.x2_nav import VISION_PERIOD


@dataclass
class Sequence:
    state: torch.Tensor
    stamp: torch.Tensor
    frames: dict[int, torch.Tensor]
    done: torch.Tensor

    def slice(self, start, end, ids):
        return Sequence(self.state[start:end, ids], self.stamp[start:end, ids],
                        {t-start: img[ids] for t, img in self.frames.items() if start <= t < end},
                        self.done[start:end, ids])

    def trace(self, actions, env, length):
        return dict(states=self.state[:length, env].cpu().clone(), stamps=self.stamp[:length, env].cpu().clone(),
                    images={t: frame[env].cpu().clone() for t, frame in self.frames.items() if t < length},
                    actions=actions[:length, env].cpu().clone())

    def replay(self, model, memory):
        means, values = [], []
        for t in range(len(self.state)):
            mu, value, memory = model(self.state[t], self.frames.get(t), self.stamp[t], memory)
            means.append(mu)
            values.append(value)
            memory = memory.reset(self.done[t])
        return torch.stack(means), torch.stack(values), memory


class Recorder:
    def __init__(self, delay):
        self.delay = delay
        self.states, self.stamps, self.ends, self.frames = [], [], [], {}

    def record(self, obs, tick):
        t = len(self.states)
        self.states.append(obs["policy"].clone())
        self.stamps.append(obs["stamp"].clone())
        if (tick - self.delay) % VISION_PERIOD == 0:
            self.frames[t] = obs["depth"].clone()
            return self.frames[t]
        return None

    def finish_step(self, done):
        self.ends.append(done.clone())

    def sequence(self):
        if len(self.ends) != len(self.states):
            raise ValueError("Unpaired observations and actions")
        return Sequence(torch.stack(self.states), torch.stack(self.stamps), self.frames, torch.stack(self.ends))
