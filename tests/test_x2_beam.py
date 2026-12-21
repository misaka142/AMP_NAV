"""Beam geometry, transfer and negative controls without Isaac Sim."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for pkg in ("che_lab", "beyondAMP", "rsl_rl_amp"):
    sys.path.insert(0, str(ROOT / "source" / pkg))

from che_lab.core.x2_nav import course_layout, depth_channels
from che_lab.core.x2_beam import beam_fraction, beam_view, beam_progress, HEAD_RADIUS
from rsl_rl_amp.modules.nav_gtrxl import BeamStudent, CourseStudent, mlp, navigation_model


def test_beam_measurement_and_schedule():
    layout = course_layout("beam", 20, 43)
    np.testing.assert_array_equal(layout, course_layout("beam", 20, 43))
    assert np.all((1.64 <= layout[:, 3]) & (layout[:, 3] <= 1.8))
    assert np.all((1.15 <= layout[:, 4]) & (layout[:, 4] <= 1.18))
    assert np.ptp(layout[:, 4]) > .015
    # Signed forward distance to the beam. Stay down until the body clears it.
    state = beam_fraction(torch.tensor([1.5, .65, .1, 0., -.40, -1.0]))
    torch.testing.assert_close(state, torch.tensor([0., 1., 1., 1., 1., 0.]))
    cloud = torch.zeros(4, 40, 64)
    cloud[0, :7, :] = 1.3
    cloud[1, :7, 25:36] = 1.3
    cloud[2] = 1.3
    found, depth = beam_view(depth_channels(cloud))
    assert found.tolist() == [True, False, False, False]
    assert 1.55 < depth[0] < 1.80 and torch.isfinite(depth).all()


def test_beam_gate_requires_crouch_and_full_exit():
    active = torch.zeros(4, dtype=torch.bool)
    center = torch.tensor([1.7] * 4)
    head = torch.tensor([[1.7, 0., .97], [1.7, 1.3, .97], [1.7, .1, 1.17], [1.7, 0., .96]])
    entered, passed, gap = beam_progress(active, head, center, center - .55, center - .40, torch.full((4,), .47))
    assert entered.tolist() == [True, False, False, True] and not passed.any()
    assert gap[0] == pytest.approx(1.15 - .97 - HEAD_RADIUS, abs=1e-5)
    head[:, 0] = 2.6
    rear = torch.tensor([2.1, 2.1, 2.1, 1.8])
    _, passed, _ = beam_progress(entered, head, center, center - .55, rear, torch.full((4,), .64))
    assert passed.tolist() == [True, False, False, False]


@torch.no_grad()
def test_no_oracle_and_per_environment_beam_memory():
    torch.set_num_threads(1)
    net = BeamStudent.transfer(CourseStudent(), mlp(104, 29))
    state = torch.zeros(3, 103)
    state[:, 94:96] = torch.tensor([3.65, 1.])
    raw = torch.zeros(3, 40, 64)
    raw[0, :7] = 1.3
    raw[1, :7, 25:32] = 1.3
    image = depth_channels(raw)
    stamp = torch.zeros(3, dtype=torch.long)
    _, _, m = net(state, image, stamp, net.initial(3))
    assert m.landmark[:, 0].tolist() == [2., -1., 0.]
    state[:, 94] = 2.
    out, _, held = net(state, image.flip(0), stamp, m)
    assert not torch.allclose(out[0], out[2])
    torch.testing.assert_close(held.landmark, m.landmark)
    reset = held.reset(torch.tensor([True, False, False]))
    assert not reset.landmark[0].any() and reset.landmark[1, 0] == -1.
    saved = {"model": net.state_dict()}
    reload = navigation_model(saved)
    reload.load_state_dict(saved["model"])
    torch.testing.assert_close(out, reload(state, None, stamp, m)[0])


def test_real_beam_depth_and_head_contact():
    """Stock X2 geometry with the task-specific guard. No policy or goal is used."""
    mj = pytest.importorskip("mujoco")
    if not (ROOT / "descriptions/robots/x2_ultra/x2_ultra.xml").is_file():
        pytest.skip("Local X2 meshes are required")
    sys.path.insert(0, str(ROOT))
    from scripts.sim2sim.run_x2_nav import head_depth
    from che_lab.core.mjcf_builder import NavigationScenario, ObstacleBox, build_arena_mjcf
    from che_lab.core.x2_beam import BEAM_SIZE, LOOK_UP
    box = ObstacleBox("beam", (1.7, 0., 1.16 + BEAM_SIZE[2] / 2), tuple(s / 2 for s in BEAM_SIZE))
    scene = NavigationScenario("beam", (0., 0.), (3.65, 0.), (box,))
    model, data, _ = build_arena_mjcf("x2", scene, head_guard_radius=HEAD_RADIUS)
    assert not beam_view(depth_channels(head_depth(model, data)))[0].item()
    data.joint("head_pitch_joint").qpos[0] = LOOK_UP
    mj.mj_forward(model, data)
    seen, distance = beam_view(depth_channels(head_depth(model, data)))
    assert seen.item() and abs(distance.item() - 1.7) < .05
    pair = {model.geom("obs_beam").id, model.geom("nav_head_guard").id}
    assert not any(set(c.geom) == pair for c in data.contact)
    data.qpos[0] = 1.50
    mj.mj_forward(model, data)
    assert any(set(c.geom) == pair for c in data.contact)
