"""Regression cases for the X2 Posture-v1 Isaac Sim replay, iteration 2500."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/che_lab"))
from che_lab.core import x2_posture as post
from che_lab.core.embodiment import get_embodiment_spec
from che_lab.core.obs_builder import build_obs_posture_5d_np, build_obs_torch, get_policy_obs_dim
from che_lab.core.walking_reward import WalkingReward


def score(cmd, pelvis, torso, joints, heading=None, drift=None):
    n = len(cmd)
    zeros = torch.zeros(n)
    p, r = torch.deg2rad(torch.tensor(pelvis).float()).T
    gravity = torch.stack([p.sin(), -p.cos()*r.sin(), -p.cos()*r.cos()], 1)
    p, r = torch.deg2rad(torch.tensor(torso).float()).T / 2
    quat = torch.stack([p.cos()*r.cos(), p.cos()*r.sin(), p.sin()*r.cos(), -p.sin()*r.sin()], 1)
    q = torch.zeros(n, 29)
    q[:, [12, 13, 14, 15, 22]] = torch.deg2rad(torch.tensor(joints).float())
    alignment = post.Alignment(q, zeros if heading is None else heading,
                               zeros if drift is None else drift, zeros)
    return post.posture_terms(cmd, cmd[:, 3], gravity, quat, q[:, 14], zeros + 1.9, q[:, 14],
                              torch.zeros(n, 2, 3), torch.ones(n, 2)*150, alignment=alignment)


def test_walking_and_both_sidestep_directions_prefer_centered_waist():
    for task in ([.5, 0, 0, .64, 0], [0, .3, 0, .64, 2], [0, -.3, 0, .64, 2]):
        cmd = torch.tensor(task).repeat(6, 1)
        terms = score(cmd, [[0, 0]]*5+[[0, 10]],
                      [[0, 0], [0, 18.5], [0, -5.8], [0, 0], [0, 2], [0, 0]],
                      [[0, 0, 0, 9, -9], [0, 16.3, 0, 9, -9], [0, -5.5, 0, 0, 0],
                       [20, 0, 0, 0, 0], [3, 2, 0, 10, -10], [0, -10, 0, 0, 0]])
        assert terms.cost[0] < .01 and terms.cost[4] < .02
        assert terms.cost[1] > .5 and terms.style[1] < .5
        assert terms.cost[2] > .06 and terms.style[2] < .95
        assert (terms.cost[[3, 5]] > .15).all()  # twisting and cancelling bends


def test_low_postures_allow_reference_flexion_but_not_spinning_or_split_arms():
    cmd = torch.tensor([[.15, 0, 0, .40, 1]]*4 + [[.35, 0, 0, .49, 1]]*2
                       + [[.15, 0, 0, .52, 1], [0., 0, 0, .38, 1]])
    drift = torch.tensor([0., 0., 0., -.9, 0., 0., 0., 0.])
    terms = score(cmd, [[16, 0], [15, 9.3], [16, 0], [16, 0], [28, 0], [9.6, 9.6], [8, 0], [16, 0]],
                  [[33, 0], [37, 19.6], [33, 0], [33, 0], [45, 0], [35, 34], [16.5, 0], [31.5, 0]],
                  [[0, 0, 17.3, -14, -11], [-26, 18, 18, -70, 46], [0, 0, 17.3, -70, 46],
                   [0, 0, 17.3, -14, -11], [0, 0, 17.3, 15, 15], [-22, 28, 18, -71, 41],
                   [0, 0, 8.5, -4, 1], [0, 0, 15.5, -39, -39]], drift=drift)
    assert (terms.cost[[0, 4, 6, 7]] < .03).all()
    assert (terms.style[[0, 4, 6, 7]] > .97).all()
    assert (terms.cost[[1, 5]] > 1.).all() and (terms.style[[1, 5]] < .25).all()
    assert (terms.cost[[2, 3]] > .20).all() and (terms.style[[2, 3]] < .8).all()


def test_heading_tracks_commanded_turns_across_pi_and_resets_per_stream():
    state = post.CommandState(2, "cpu", .02)
    state.reset(torch.arange(2), torch.tensor([3., 3.]), torch.tensor([.635, .42]))
    cmd = torch.tensor([[.3, 0., .5, .635, 0.], [.16, 0., 0., .42, 1.]])
    for i in range(1, 101):
        state.advance(cmd, torch.tensor([3. + .01*i - 2*torch.pi]*2))
    assert state.error[0].abs() < 1e-4 and state.drift[0].abs() < 1e-4
    assert abs(state.error[1] - 1) < 1e-4 and abs(state.drift[1] - .5) < .01
    state.reset(torch.tensor([0]), torch.tensor([-.7]), torch.tensor([.49]))
    assert state.error[0] == state.drift[0] == 0 and state.error[1] > .99
    assert abs(state.target[0]+.7) < 1e-5
    terms = score(cmd, [[0, 0], [16, 0]], [[0, 0], [33, 0]],
                  [[0, 0, 0, 0, 0], [0, 0, 17, 0, 0]], heading=state.error)
    assert terms.cost[1] > terms.cost[0] + .25 and terms.style[1] < .6


def test_roll_cannot_masquerade_as_forward_flexion():
    cmd = torch.tensor([[.35, 0., 0., .49, 1.]]*2)
    terms = score(cmd, [[12, 0], [12, 10]], [[30, 0], [30, 34]], [[0, 0, 18, 0, 0]]*2)
    torch.testing.assert_close(terms.logs["torso_pitch_deg"], torch.tensor([30., 30.]))
    assert terms.cost[1] > terms.cost[0] + .4


def test_abrupt_command_is_slewed_once_per_control_tick_not_per_observation():
    state = post.CommandState(3, "cpu", .02)
    state.reset(torch.arange(3), torch.zeros(3), torch.tensor([.635, .40, .635]))
    raw = torch.tensor([[.15, 0., 0., .40, 1.], [.15, 0., 0., .40, 1.], [0., -.3, 0., .64, 2.]])
    start = raw.clone()
    first = state.commands(raw)
    assert .629 <= first[0, 3] < .635 and first[0, 4] == 0
    torch.testing.assert_close(first[1:], raw[1:])
    for i in range(60):
        cmd = state.commands(raw)
        torch.testing.assert_close(cmd, state.commands(raw))
        if i == 0:
            torch.testing.assert_close(cmd, first)
        state.advance(cmd, torch.zeros(3))
    torch.testing.assert_close(raw, start)
    torch.testing.assert_close(cmd, raw)


def test_heading_observation_is_periodic_and_numpy_torch_identical():
    spec = get_embodiment_spec("x2")
    q = torch.tensor(spec.default_active_pos)
    z = torch.zeros(3)
    cmd = torch.tensor([.15, 0., 0., .4, 1.])
    dim = get_policy_obs_dim(spec, "posture_5d", height_error=True, heading_error=True)
    a = build_obs_posture_5d_np(spec, z.numpy(), z.numpy(), .42, cmd.numpy(), q.numpy(), q.numpy(),
                                q.numpy(), height_error=True, heading_error=.2)
    b = build_obs_torch(spec, "posture_5d", z[None], z[None], q[None], q[None], q[None],
                        torch.tensor([.42]), cmd[None], height_error=True,
                        heading_error=torch.tensor([.2 + 2*torch.pi]))
    assert dim == 104 == len(a)
    torch.testing.assert_close(b[0], torch.from_numpy(a))
    torch.testing.assert_close(b[0, -3:], torch.tensor([.2, .19866933, -.01993342]))


def test_progress_measured_against_command_heading_not_turning_pelvis():
    gait = WalkingReward(2, "cpu", .02)
    cmd = torch.tensor([[.3, 0., 0., .49, 1.]]*2)
    z = torch.zeros(2)
    feet = torch.tensor([[[0., .12, .073], [0., -.12, .073]]]*2)
    for i in range(30):
        xy = torch.tensor([[.006*i, 0., .49], [0., .006*i, .49]])
        _, logs = gait.task(cmd, torch.tensor([0., torch.pi/2]), xy, z, z, feet,
                            feet*0, torch.ones(2, 2)*150, z, z, progress_yaw=z)
    torch.testing.assert_close(logs["along_mps"], torch.tensor([.3, 0.]))
    assert logs["style_gate"][1] < .06


def test_roll_and_twist_targets_allow_motion_but_not_large_sustained_drives():
    request = torch.tensor([[.09, -.08], [1., -1.], [-1., 1.]])
    applied, excess = post.limit_twist_roll(request)
    torch.testing.assert_close(applied[0], request[0])
    torch.testing.assert_close(applied[1], -applied[2])
    assert applied[:, 0].abs().max() < .4 and applied[:, 1].abs().max() < .25
    assert excess[0] == 0 and (excess[1:] > .5).all()


def test_scheduled_training_includes_straight_side_and_switch_commands():
    torch.manual_seed(7)
    n = 3072
    schedule = post.SquatSchedule(n, "cpu", .02, aligned=True)
    cmd = torch.tensor([[.5, .08, -.15, .64, 0.], [.08, -.3, .12, .64, 2.],
                        [.35, 0., 0., .49, 1.]]).repeat(n//3, 1)
    schedule.reset(torch.arange(n), cmd)
    for i in range(170):
        schedule.advance(cmd)
    for group, axis in [(cmd[::3], 1), (cmd[1::3], 0)]:
        pure = (group[:, axis] == 0.) & (group[:, 2] == 0.)
        assert .35 < pure.float().mean() < .65
    moving = cmd[2::3]
    assert ((moving[:, 0] == .35) & (moving[:, 3] == .49)).any()
    assert (moving[:, 1:3] == 0.).all()


@pytest.mark.parametrize("name", ["crouch_transition_40", "crouch_transition_42", "crouch_walk_deep",
                                  "crouch_transition", "crouch_transition_mid", "crouch_planted_38"])
def test_v4_clips_allow_natural_forward_flexion(name):
    path = ROOT / "data/motions/x2_ultra_v4" / (name + ".npz")
    if not path.exists():
        pytest.skip("Local V4 motions required")
    with np.load(path) as f:
        q = torch.from_numpy(f["joint_pos"])
        height = torch.from_numpy(f["root_pos_w"][:, 2])
        cmd = post.reference_commands(torch.from_numpy(f["commands_5d"]), height)
        quat = torch.from_numpy(f["body_quat_w"][:, list(f["body_names"]).index("torso_link")])
        w, x, y, z = torch.from_numpy(f["root_quat_w"]).T
        g = torch.stack((2*(w*y-x*z), -2*(y*z+w*x), 2*(x*x+y*y)-1), 1)
        zero = torch.zeros_like(w)
        terms = post.posture_terms(cmd, height, g, quat, q[:, 14],
                                   q[:, [3, 9]].mean(1), q[:, 14], torch.zeros(len(q), 2, 3),
                                   torch.from_numpy(f["foot_contact"]).float()*150,
                                   alignment=post.Alignment(q, zero, zero, zero))
        assert terms.cost.max() < .03 and terms.style.min() > .98
