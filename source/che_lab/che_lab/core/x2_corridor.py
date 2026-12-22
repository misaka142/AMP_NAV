"""Physical checkpoints shared by Isaac Sim and MuJoCo, outside the policy."""
import torch

from .x2_beam import beam_progress
from .x2_door import door_progress
from .x2_nav import POST_SIZE, course_layout

CORRIDOR_SECONDS = 48.
MIXED_SECONDS = 68.
MIXED_WIDTH = .56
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
    if landmarks is not None:
        ticks["bypass"] = next((int(k) for k in landmarks if abs(k) == 1), 0)
    return ticks


def route_name(row):
    return "".join(k for _, k in sorted((row[i], k) for i,k in ((3,"P"),(5,"B"),(7,"D"),(9,"P"))
                                        if row[i] > 0))


class MixedMeter:
    """Two ordered checkpoints per object. Only physical positions advance the counter."""
    def __init__(self, layout, thickness):
        self.layout = layout
        self.thickness = thickness
        self.routes = None
        self.order, self.count = self._indices(layout)
        self.stage = torch.zeros_like(self.count)
        self.early = torch.zeros_like(self.stage, dtype=torch.bool)

    @staticmethod
    def _indices(layout):
        positions = layout[:, [3, 5, 7, 9]]
        return positions.masked_fill(positions == 0, float("inf")).argsort(1), (positions > 0).sum(1)

    def prepare_routes(self, seed):
        """Training only. Precompute routes so asynchronous resets stay on the GPU."""
        n = len(self.layout)
        # Draw complete blocks of 12 so even small batches encounter repeated posts.
        layouts = course_layout("mixed", 12 * n, seed)
        self.routes = torch.as_tensor(layouts, device=self.layout.device).view(n, 12, -1)
        self.episode = torch.arange(n, device=self.layout.device)

    def reset(self, ids):
        if self.routes is not None:
            selected = self.routes[ids, self.episode[ids] % self.routes.shape[1]]
            self.layout[ids] = selected
            self.order[ids], self.count[ids] = self._indices(selected)
            self.episode[ids] += 1
        self.stage[ids] = 0
        self.early[ids] = False

    def step(self, base, head, rear, yaw):
        x, y, height = base.unbind(1)
        post, _, beam, bottom, door, cy, repeat, _ = self.layout[:, 3:].unbind(1)
        index = self.stage // 2
        which = self.order.gather(1, index.clamp_max(3)[:, None]).squeeze(1)
        inside = self.stage % 2 == 1
        under, up, self.gap = beam_progress(inside, head, beam, bottom, rear, height)
        entered, out, forward = door_progress(inside, x-door, y-cy, rear-door, yaw, self.thickness,
                                               width=MIXED_WIDTH)
        self.early |= (which == 2) & inside & ~out & (yaw.sin().abs() <= .94)
        pole = torch.where(which == 3, repeat, post)
        start = torch.where(which == 1, under, torch.where(which == 2, entered, x >= pole))
        finish = torch.where(which == 1, up & (height >= .58),
                             torch.where(which == 2, forward, rear > pole + POST_SIZE[0]/2 + .20))
        self.stage += ((index < self.count) & torch.where(inside, finish, start)).long()
        return (self.stage == 2*self.count) & ~self.early
