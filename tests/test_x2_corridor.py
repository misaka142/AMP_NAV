"""One continuous beam, doorway and post trial without policy or sensor resets."""
import sys
from pathlib import Path

import numpy as np
import torch

for pkg in ("che_lab", "beyondAMP", "rsl_rl_amp"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source" / pkg))

from che_lab.core.x2_nav import course_layout, depth_channels
from rsl_rl_amp.modules import nav_gtrxl as nav


def test_corridor_layout_is_seeded_and_spaced():
    rows = course_layout("corridor", 50, 747)
    np.testing.assert_array_equal(rows, course_layout("corridor", 50, 747))
    gx, gy, yaw, post, side, beam, bottom, door = rows.T
    assert (beam < door - 3.7).all() and (door < post - 4.).all()
    assert (post < gx - 2.).all() and not gy.any()
    assert side.min() < 0 < side.max() and np.ptp(bottom) > .02


@torch.no_grad()
def test_acquire_after_cache_full_without_reset():
    torch.set_num_threads(1)
    assert hasattr(nav, "CorridorStudent")
    net = nav.CorridorStudent.transfer(nav.DoorStudent()).eval()
    assert type(nav.navigation_model(dict(model=net.state_dict()))) is type(net)
    obs = torch.zeros(1, 103)
    obs[:, 95] = 1.
    z = torch.zeros(4, 40, 64)
    z[0, :6] = 1.4
    z[1, :16, :29] = z[1, :16, 35:] = 2.1
    z[2, :16, 27:33] = 1.5
    images = depth_channels(z)
    m = net.initial(1)
    def see(index, remaining, tick):
        nonlocal m
        obs[:, 94] = remaining
        _, _, m = net(obs, images[index:index+1], torch.tensor([tick]), m)
        return int(m.landmark[0, 0])
    assert see(0, 12., 0) == 2
    for t in range(1, 35):
        assert see(1, 11., t*5) == 2
    assert see(1, 8.9, 170) == 2
    assert see(1, 8.9, 175) == 3
    assert see(2, 6., 180) == 3
    assert see(3, 4., 185) == 0
    assert see(2, 3.8, 190) == -1
    assert int(m.length) == 32
    assert not m.reset(torch.tensor([True])).landmark.any()


def test_door_uses_initial_goal_axis_on_an_angled_start():
    net = nav.CorridorStudent()
    obs = torch.zeros(1, 103)
    obs[:, 94] = 6.
    obs[:, 95], obs[:, 96] = np.cos(.045), -np.sin(.045)
    z = torch.full((1, 40, 64), 2.1)
    z[:, :, 29:35] = 0.
    mark = net.observe_landmark(obs, depth_channels(z), torch.tensor([0]), net.initial(1), obs[:, 94])
    assert mark[0, 0] == 3.
    torch.testing.assert_close(mark[0, 2], torch.tensor(-.045))


def test_post_side_is_relative_to_corridor_after_turn():
    net = nav.CorridorStudent()
    obs = torch.zeros(1, 103)
    yaw = -.13
    obs[:, 101], obs[:, 102] = np.sin(yaw), np.cos(yaw) - 1.
    obs[:, 94] = 4.6
    obs[:, 95], obs[:, 96] = np.cos(yaw), -np.sin(yaw)
    z = torch.zeros(1, 40, 64)
    z[:, :10, 28:34] = 1.78  # left of image centre, but right of the travel axis
    seen = net.observe_landmark(obs, depth_channels(z), torch.tensor([20]), net.initial(1), obs[:, 94])
    assert seen[0, 0] == 1.


def test_ordered_passage_prevents_shortcuts_and_early_turn():
    from che_lab.core import x2_corridor as corridor
    layout = torch.tensor(course_layout("corridor", 2, 747))
    meter = corridor.CorridorMeter(layout, .48)
    flat = torch.zeros(2)
    def step(x, yaw, z=.64):
        head = torch.stack((x, flat, flat+z+.49), 1)
        base = torch.stack((x, flat, flat+z), 1)
        return meter.step(base, head, x-.18, yaw)
    assert not step(layout[:, 0], flat).any()
    step(layout[:, 5], flat, .47)
    step(layout[:, 5]+1., flat)
    step(layout[:, 7], flat-1.57)
    step(layout[:, 7]+.1, torch.tensor([0., -1.57]))
    assert meter.early.tolist() == [True, False]
    step(layout[:, 7]+1., flat-1.57)
    step(layout[:, 7]+2., flat)
    assert not step(layout[:, 3]-.1, flat).any()
    assert step(layout[:, 0], flat).tolist() == [False, True]
    meter.reset(torch.tensor([1]))
    assert not step(layout[:, 0], flat).any()


def test_report_remembers_post_direction_and_transient_milestones():
    from che_lab.core.x2_corridor import milestones
    row = milestones([0, 1, 2, 3, 5, 5, 6], [2, 0, 3, 0, -1, -1, 0])
    assert row["out_door_tick"] == 4 and row["past_post_tick"] == 6
    assert row["bypass"] == -1


def test_failure_replay_saves_only_selected_stream_before_reset():
    from rsl_rl_amp.storage.nav_sequence import Sequence
    obs = torch.arange(8).view(4, 2)
    seq = Sequence(obs[..., None], obs, {0: obs[0], 3: obs[3]}, obs.bool())
    trace = seq.trace(obs[..., None], 1, 3)
    assert trace["stamps"].tolist() == [1, 3, 5]
    assert list(trace["images"]) == [0] and trace["images"][0].item() == 1
    assert trace["actions"].flatten().tolist() == [1, 3, 5]
