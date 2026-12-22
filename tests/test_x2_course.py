"""Checks for the X2 transfer policy, camera landmark and seeded courses."""
import sys
from pathlib import Path

import numpy as np
import torch
import pytest

ROOT = Path(__file__).resolve().parents[1]
for pkg in ("che_lab", "beyondAMP", "rsl_rl_amp"):
    sys.path.insert(0, str(ROOT / "source" / pkg))

from che_lab.core.x2_nav import course_layout, course_steering, depth_channels, ankle_brake, pillar_contact
from rsl_rl_amp.modules.nav_gtrxl import CourseStudent, WalkStopStudent, navigation_model, mlp


def test_layout_is_repeatable_and_mirrored():
    a = course_layout("turn", 50, 922)
    np.testing.assert_array_equal(a, course_layout("turn", 50, 922))
    assert not np.array_equal(a, course_layout("turn", 50, 923))
    assert np.ptp(a[:, 0]) > 1 and np.ptp(a[:, 1]) > .8 and np.ptp(a[:, 2]) > .2
    p = course_layout("pillar", 20, 11)
    assert (p[:, 4] > 0).sum() == (p[:, 4] < 0).sum() == 10
    assert (p[:, 0] > p[:, 3] + 1.).all()
    with pytest.raises(ValueError):
        course_layout("unknown", 20, 0)


def test_ankle_balance_is_bounded_and_local():
    x = torch.zeros(5, 103)
    x[:, 3] = torch.tensor([.1, .2, .4, -.1, .5])
    x[:, 1] = torch.tensor([0., .01, 0., 0., 0.])
    x[:, 94] = torch.tensor([0., 0., 0., 0., .5])
    x[:, 95] = 1
    corr = ankle_brake(x)
    torch.testing.assert_close(corr, torch.tensor([0., .098, .12, 0., 0.]))


def test_braking_restores_heading_without_chasing_the_goal_behind():
    x = torch.tensor([-.08, .10, .20, .60, 1.2, 1.2])
    y = torch.tensor([.01, -.01, .1, 0., .12, .12])
    sn = torch.tensor([-.6, .6, 0., .6, -.6, .6])
    lateral, turn = course_steering(x, y, sn)
    assert turn[0] > 0 and turn[1] < 0 and turn[2] == 0
    torch.testing.assert_close(turn[3], .5 * turn[1])
    torch.testing.assert_close(lateral[:4], torch.zeros(4))
    torch.testing.assert_close(turn[4:], torch.tensor([.1, .1]))
    torch.testing.assert_close(lateral[4:], torch.tensor([.054, .054]))


def test_substep_contact_terminates_even_when_last_force_is_zero():
    h = torch.zeros(2, 4, 1, 3)
    h[0, 1, 0, 1] = -7.
    assert pillar_contact(h).tolist() == [True, False]


@torch.no_grad()
def test_policy_depth_memory_reset_replay_and_reload():
    torch.set_num_threads(1)
    base = WalkStopStudent()
    model = CourseStudent.transfer(base, mlp(104, 29)).eval()
    saved = {"model": model.state_dict()}
    reloaded = navigation_model(saved)
    reloaded.load_state_dict(saved["model"])
    assert float(reloaded.right_margin) == pytest.approx(.42)
    old = {"model": {k: v for k, v in saved["model"].items() if k != "right_margin"}}
    previous = navigation_model(old)
    previous.load_state_dict(old["model"])
    assert float(previous.right_margin) == 0.
    assert previous.return_window.tolist() == pytest.approx([.90, .60])
    new = {"model": dict(saved["model"], return_window=torch.tensor([.67, .72]))}
    updated = navigation_model(new)
    updated.load_state_dict(new["model"])
    assert updated.return_window.tolist() == pytest.approx([.67, .72])
    obs = torch.zeros(3, 103)
    obs[:, 94:96] = torch.tensor([4.2, 1.])
    raw = torch.full((3, 40, 64), 5.)
    raw[0, :6, 26:33] = 1.4
    raw[1, :6, 31:38] = 1.4
    raw[2, :6] = 0
    image = depth_channels(raw)
    stamps = torch.zeros(3, dtype=torch.long)
    a, _, m = model(obs, image, stamps, model.initial(3))
    assert m.landmark[:, 0].tolist() == [-1., 1., 0.]
    assert not torch.allclose(a[0], a[1])
    b, _, n = reloaded(obs, image, stamps, reloaded.initial(3))
    torch.testing.assert_close(a, b)
    _, _, repeat = model(obs, image.flip(0), stamps, m)
    for x, y in zip(n, repeat):
        torch.testing.assert_close(x, y)
    _, _, later = model(obs, image.flip(0), stamps + 5, m)
    torch.testing.assert_close(later.landmark[:2], m.landmark[:2])
    reset = m.reset(torch.tensor([True, False, False]))
    assert not reset.landmark[0].any() and reset.landmark[1, 0] == 1.
    assert reset.length.tolist() == [0, 1, 1]
    assert isinstance(navigation_model({"model":base.state_dict()}), WalkStopStudent)
