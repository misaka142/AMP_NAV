"""Four-leg passage and balance regressions. No Isaac Sim required."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "source/che_lab", ROOT / "source/rsl_rl_amp", ROOT / "source/beyondAMP"):
    sys.path.insert(0, str(folder))

from che_lab.core.x2_nav import course_layout, depth_channels
from che_lab.core.x2_beam import HEAD_RADIUS, LOOK_UP, crouch_recovery
from che_lab.core.x2_table import (
    LEG, TABLE_ID, TableMeter, check_table, table_fraction, table_panels, table_view,
)
from che_lab.core.x2_transfer import PushSchedule, sample_dynamics
from rsl_rl_amp.modules.nav_gtrxl import RobustStudent


def test_table_layout_and_batched_collision_faces():
    layout = course_layout("table", 30, 43)
    np.testing.assert_array_equal(layout, course_layout("table", 30, 43))
    assert np.all(np.ptp(layout[:, 3:], axis=0) > .08)
    for row in layout:
        check_table(*row[4:])
    layout = torch.tensor(layout)
    front, bottom, length, width = layout[:, 3:].unbind(1)
    parts = {name: (size, xyz) for name, size, xyz in table_panels(layout)}
    assert len(parts) == 10
    for name, sign, edge in (("Front", 1, front), ("Rear", -1, front+length)):
        size, xyz = parts["Top"+name]
        torch.testing.assert_close(xyz[:, 0] - sign * size[0]/2, edge)
        torch.testing.assert_close(xyz[:, 2] - size[2]/2, bottom)
        for side in ("Left", "Right"):
            size, leg = parts[name+side+"Upper"]
            torch.testing.assert_close(leg[:, 1].abs() - LEG/2, width/2)
            torch.testing.assert_close(leg[:, 0] - sign * LEG/2, edge)
            torch.testing.assert_close(leg[:, 2] + size[2]/2, bottom)


@pytest.mark.parametrize("dims", [(.75, .8, 1.), (1.16, 1.5, 1.), (1.16, .8, .6), (np.nan, None, None)])
def test_reject_out_of_envelope(dims):
    with pytest.raises(ValueError):
        check_table(*dims)


def test_table_requires_both_ends_no_side_bypass_and_no_early_rise():
    meter = TableMeter(torch.tensor([[4., 0., 0., 1.5, 1.15, 1., 1.]] * 3))
    def step(x, rear, heights=(.47, .47, .47)):
        head = torch.tensor([[x, 0., .94], [x, .53, .94], [x, 0., .94]])
        base = head.clone()
        base[:, 2] = torch.tensor(heights)
        return meter.step(base, head, torch.full((3,), rear))
    assert not step(2.45, 2.).any()
    assert not step(1.53, 1.1).any()
    assert meter.stage.tolist() == [1, 0, 1]
    step(2., 1.6, (.47, .47, .57))
    assert meter.early.tolist() == [False, False, True]
    assert not step(2.47, 2.10).any()
    assert not step(3., 2.60).any()
    assert step(3.2, 2.71).tolist() == [True, False, False]
    meter.reset(torch.tensor([2]))
    assert not meter.early.any() and meter.stage.tolist() == [3, 0, 0]


@torch.no_grad()
def test_table_depth_latch_release_and_reset_without_layout_inputs():
    z = torch.zeros(4, 40, 64)
    z[0, 5, 18:46] = 1.35
    z[0, 6:20, 19:21] = z[0, 6:20, 43:45] = 1.45
    z[1, :7] = 1.35  # beam
    z[2, :, :27] = z[2, :, 37:] = 1.45  # wall
    image = depth_channels(z)
    found, distance = table_view(image)
    assert found.tolist() == [True, False, False, False]
    assert 1.4 < distance[0] < 1.65
    net = RobustStudent()
    obs = torch.zeros(4, 103)
    obs[:, 94:96] = torch.tensor([4.65, 1.])
    stamp = torch.zeros(4, dtype=torch.long)
    _, _, memory = net(obs, image, stamp, net.initial(4))
    assert memory.landmark[0, 0] == TABLE_ID
    blank = torch.zeros_like(image)
    obs[:, 94] = 1.80
    obs[:, 100] = .7
    action, _, held = net(obs, blank, stamp, memory)
    torch.testing.assert_close(held.landmark, memory.landmark)
    assert table_fraction(torch.tensor([-1.3])).item() == 1.
    stopped = net(obs, blank, stamp, net.initial(4))[0]
    assert not torch.allclose(stopped[0], action[0])
    obs[:, 94] = .55
    assert net(obs, blank, stamp+5, memory)[2].landmark[0, 0] == 0.
    reset = held.reset(torch.tensor([True, False, False, False]))
    assert not reset.landmark[0].any()


def test_real_thin_top_four_legs_and_collision():
    mj = pytest.importorskip("mujoco")
    if not (ROOT / "descriptions/robots/x2_ultra/x2_ultra.xml").is_file():
        pytest.skip("Local X2 meshes are required")
    from scripts.sim2sim.run_x2_nav import head_depth, table_boxes
    from che_lab.core.mjcf_builder import NavigationScenario, build_arena_mjcf
    boxes = table_boxes(1.54, 1.15, .9, .96)
    assert len(boxes) == 5
    scene = NavigationScenario("table", (0., 0.), (4.65, 0.), boxes)
    model, data, _ = build_arena_mjcf("x2", scene, head_guard_radius=HEAD_RADIUS)
    data.joint("head_pitch_joint").qpos[0] = LOOK_UP
    mj.mj_forward(model, data)
    seen, distance = table_view(depth_channels(head_depth(model, data)))
    assert seen.item() and abs(distance.item() - 1.54) < .06
    data.qpos[0] = 1.65
    mj.mj_forward(model, data)
    pair = {model.geom("obs_top").id, model.geom("nav_head_guard").id}
    assert any(set(c.geom) == pair for c in data.contact)


def test_bounded_hip_feedback_and_direction():
    state = torch.zeros(5, 103)
    state[:, 3] = torch.tensor([.20, .32, .32, .32, .80])
    state[:, 1] = torch.tensor([.4, -.1, 0., .1, .4])
    a = crouch_recovery(state)
    assert a[0] == 0 and 0 < a[1] < a[2] < a[3] < a[4] <= .12


def test_seeded_dynamics_and_one_shot_push():
    assert sample_dynamics("wide", 48) == sample_dynamics("wide", 48)
    robots = [sample_dynamics("grip", i) for i in range(30)]
    assert len(set(robots)) == 30
    for p in robots:
        assert 1.08 <= p.friction <= 1.30 and .95 <= p.mass <= 1.05
        assert .95 <= p.stiffness <= 1.05 and .9 <= p.damping <= 1.1
        assert .06 <= np.hypot(p.push_x, p.push_y) <= .18
    push = PushSchedule("table", torch.tensor([2, 3]))
    low = torch.tensor([.48, .47])
    assert not push.step(low).any()
    assert not push.step(torch.tensor([.64, .47])).any()
    assert push.step(low).tolist() == [False, True]
    assert push.step(low).tolist() == [True, False]
    push.reset(torch.tensor([0]))
    assert not push.step(low).any()
    assert push.step(low).tolist() == [True, False]
