"""Depth, memory and physical transit checks for the X2 doorway."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for pkg in ("che_lab", "beyondAMP", "rsl_rl_amp"):
    sys.path.insert(0, str(ROOT / "source" / pkg))

from che_lab.core.x2_nav import course_layout, depth_channels
from che_lab.core.x2_door import DOOR_ID, door_features, door_view, door_progress, side_fraction
from rsl_rl_amp.modules.nav_gtrxl import BeamStudent, DoorStudent, mlp, navigation_model


def depth():
    z = torch.zeros(5, 40, 64)
    z[:3, :14] = 2.1
    z[0, :14, 29:35] = 0.  # both sides in view
    z[1, :14, :35] = 0.    # one jamb
    z[3, :12, 25:35] = 1.6  # post
    return depth_channels(z)


def test_door_needs_two_jambs_and_opening():
    found, center = door_view(depth())
    assert found.tolist() == [True, False, False, False, False]
    assert 2.50 < center[0] < 2.72 and torch.isfinite(center).all()
    layout = course_layout("door", 20, 42)
    np.testing.assert_array_equal(layout, course_layout("door", 20, 42))
    assert np.ptp(layout[:, 2]) > .05 and np.ptp(layout[:, 3]) > .15


def test_sidestep_corrects_drift_before_the_jamb():
    # At -90 degrees, positive body x moves back toward negative world y.
    drift = torch.tensor([.03, -.03])
    phase, features = door_features(torch.zeros(2), drift, torch.full((2,), -np.pi / 2))
    assert phase.eq(1).all()
    assert (features[:, 0] * drift > 0).all()


def test_tuck_in_physical_joint_coordinates():
    from che_lab.core.embodiment import get_embodiment_spec
    spec = get_embodiment_spec("x2", 29)
    raw = torch.ones(2, 29)
    adjusted = DoorStudent.tuck(raw, torch.tensor([[0.], [1.]]))
    torch.testing.assert_close(adjusted[0], raw[0])
    target = spec.default_active_pos + adjusted[1].numpy() * spec.active_action_scale
    np.testing.assert_allclose(target[[15, 18, 22, 25]], [.32, -.32, .32, -.32], atol=1e-6)


def test_turn_clear_and_recover():
    torch.testing.assert_close(side_fraction(torch.tensor([2.6, 1., 0., -.75, -2.])),
                               torch.tensor([0., 1., 1., 1., 0.]))
    flags = torch.zeros(3, dtype=torch.bool)
    rel = torch.tensor([0., 0., 0.])
    def step(entered, dx, rear, angle):
        return door_progress(entered, dx + rel, rel, torch.tensor(rear), torch.tensor(angle), .48)
    entered, clear, ready = step(flags, 0., [-.5]*3, [-1.55, 0., -1.5])
    assert entered.tolist() == [True, False, True] and not clear.any() and not ready.any()
    _, clear, ready = step(entered, 1., [.7, .7, .3], [-1.5, 0., 0.])
    assert clear.tolist() == [True, False, False] and not ready.any()
    _, _, ready = step(entered, 1.5, [.7]*3, [0., 0., .9])
    assert ready.tolist() == [True, False, False]


@torch.no_grad()
def test_door_locks_visual_range_and_forgets_on_reset():
    torch.set_num_threads(1)
    base = BeamStudent()
    net = DoorStudent.transfer(base, mlp(104, 29)).eval()
    obs = torch.zeros(5, 103)
    obs[:, 94:96] = torch.tensor([6., 1.])
    stamp = torch.zeros(5, dtype=torch.long)
    _, _, m = net(obs, depth(), stamp, net.initial(5))
    assert m.landmark[0, 0] == DOOR_ID
    assert not (m.landmark[1:, 0] == DOOR_ID).any()
    obs[:, 94] = 3.4
    out, _, held = net(obs, depth().flip(0), stamp, m)
    torch.testing.assert_close(m.landmark, held.landmark)
    assert not torch.allclose(out[0], out[-1])
    prev = base(obs, None, stamp, base.initial(5))[0]
    torch.testing.assert_close(out[-1], prev[-1])
    assert not held.reset(torch.ones(5, dtype=torch.bool)).landmark.any()
    saved = dict(model=net.state_dict())
    other = navigation_model(saved)
    other.load_state_dict(saved["model"])
    torch.testing.assert_close(out, other(obs, None, stamp, m)[0])


def test_real_door_depth_across_approach_angles():
    mj = pytest.importorskip("mujoco")
    if not (ROOT / "descriptions/robots/x2_ultra/x2_ultra.xml").is_file():
        pytest.skip("Local X2 meshes are required")
    sys.path.insert(0, str(ROOT))
    from scripts.sim2sim.run_x2_nav import head_depth
    from che_lab.core.embodiment import get_embodiment_spec
    from che_lab.core.mjcf_builder import build_arena_mjcf, reset_robot_in_mujoco
    from che_lab.core.x2_beam import LOOK_UP
    model, data, _ = build_arena_mjcf("x2", "narrow_gap")
    spec = get_embodiment_spec("x2", 29)
    for distance, yaw in [(2.48, -.05), (2.6, 0.), (2.72, .05)]:
        reset_robot_in_mujoco(model, data, spec, start_xy=(1.6-distance, 0.), yaw=yaw)
        data.joint("head_pitch_joint").qpos[0] = LOOK_UP
        mj.mj_forward(model, data)
        seen, estimate = door_view(depth_channels(head_depth(model, data)))
        assert seen.item() and abs(estimate.item() - distance) < .03
    bypass = torch.zeros(1, dtype=torch.bool)
    assert not door_progress(bypass, torch.zeros(1), torch.ones(1), torch.ones(1),
                             torch.tensor([-1.55]), .48)[0].item()
