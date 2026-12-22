"""Physical checkpoints shared by Isaac Sim and MuJoCo, outside the policy."""
import torch

from .x2_beam import beam_progress
from .x2_door import door_progress
from .x2_nav import POST_SIZE

CORRIDOR_SECONDS = 48.
STAGES = ("under_beam", "stood_up", "in_door", "out_door", "facing_forward", "past_post")


class CorridorMeter:
    def __init__(self, layout, thickness):
        self.layout = layout
        self.thickness = thickness
        self.stage = torch.zeros(len(layout), dtype=torch.long, device=layout.device)
        self.early = torch.zeros_like(self.stage, dtype=torch.bool)

    def reset(self, ids):
        self.stage[ids] = 0
        self.early[ids] = False

    def step(self, base, head, rear, yaw):
        """Require ordered milestones, with no return to forward walking inside the jambs."""
        x, y, height = base.unbind(1)
        post, _, beam, bottom, door = self.layout[:, 3:].unbind(1)
        under, clear, self.gap = beam_progress(self.stage >= 1, head, beam, bottom, rear, height)
        entered, passed, forward = door_progress(self.stage >= 3, x-door, y, rear-door, yaw, self.thickness)
        self.early |= (self.stage == 3) & ~passed & (yaw.sin().abs() <= .94)
        checks = (under, clear & (height >= .58), entered, passed, forward,
                  rear > post + POST_SIZE[0] / 2 + .20)
        for i, condition in enumerate(checks):
            self.stage += ((self.stage == i) & condition).long()
        return (self.stage == len(STAGES)) & ~self.early


def milestones(stages, landmarks):
    ticks = {name + "_tick": next((t for t, s in enumerate(stages) if s >= i), "")
             for i, name in enumerate(STAGES, 1)}
    ticks["bypass"] = next((int(k) for k in landmarks if abs(k) == 1), 0)
    return ticks
