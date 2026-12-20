"""Posture regressions from the X2 V4 replay. No Isaac Sim imports."""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/che_lab"))
from che_lab.core import x2_posture as post


def test_planted_and_moving_squats_start_standing_and_recover():
    torch.manual_seed(13)
    n = 1024
    schedule = post.SquatSchedule(n, "cpu", .02)
    cmd = torch.tensor([.3, .1, .2, .49, 1.]).repeat(n, 1)
    cmd[-2:] = torch.tensor([[.5, 0, 0, .64, 0], [0, .3, 0, .64, 2]])
    original = cmd.clone()
    schedule.reset(torch.arange(n), cmd)
    frames = [cmd.clone()]
    for _ in range(399):
        schedule.advance(cmd)
        frames.append(cmd.clone())
    trajectory = torch.stack(frames)
    torch.testing.assert_close(trajectory[:, -2:], original[-2:].expand(400, -1, -1))
    h = trajectory[:, :-2, 3]
    assert (h[0] > .63).all() and (h[-1] > .63).all()
    assert h.diff(dim=0).abs().max() < .006
    torch.testing.assert_close(h[150:250], h[200].expand(100, -1))
    assert (trajectory[200, :-2, 4] == 1).all()
    static = cmd[:-2, 0] == 0
    assert .3 < static.float().mean() < .7
    assert (trajectory[:, :-2, 1:3] == 0).all()
    assert (trajectory[:, :-2, 0][:, static] == 0).all()
    assert (cmd[:-2, 0][~static] > .12).all()
    assert h[:, static].min().item() <= .381
    assert .399 < h[:, ~static].min().item() < .401
    assert h.max() <= .64
    assert (cmd[:-2, 0][h[200] < .43] <= .22).all()
    # An RSI or manual command in a partially reset environment must survive.
    cmd[0] = original[-1]
    schedule.cancel(torch.tensor([0]))
    for _ in range(200):
        schedule.advance(cmd)
    torch.testing.assert_close(cmd[0], original[-1])
    torch.testing.assert_close(cmd[1:, 3], trajectory[199, 1:, 3])


def evaluate(cmd, height, pelvis, torso, waist, knees, request, contact):
    pelvis, torso, waist, knees, request = [
        torch.deg2rad(torch.tensor(t, dtype=torch.float32))
        for t in (pelvis, torso, waist, knees, request)
    ]
    zero = torch.zeros_like(pelvis)
    gravity = torch.stack([pelvis.sin(), zero, -pelvis.cos()], dim=1)
    quat = torch.stack([(torso / 2).cos(), zero, (torso / 2).sin(), zero], dim=1)
    return post.posture_terms(
        cmd, torch.tensor(height), gravity, quat, waist, knees, request,
        torch.zeros(len(cmd), 2, 3), torch.tensor(contact).float() * 160.,
    )


def test_backward_pelvis_and_waist_are_separate_errors_even_if_they_cancel():
    for task in ([.5, 0., 0., .64, 0.], [0., .3, 0., .64, 2.]):
        cmd = torch.tensor(task).repeat(5, 1)
        score = evaluate(cmd, [.635]*5, [0,-12,-12,0,0], [0,-30,0,-18,0],
                         [0,-18,12,-18,0], [43]*5, [0,-28,12,-18,-28], [[1,0]]*5)
        assert score.cost[0] < .01
        assert score.cost[1] > 1
        assert (score.cost[2:] > .1).all()
        assert score.style[0] > .95 and score.style[1] < .4
        assert abs(score.logs["torso_pitch_deg"][1].item() + 30) < .01


def test_deep_reference_beats_v4_half_squat_and_stationary_stepping():
    cmd = torch.tensor([0.,0.,0.,.38,1.]).repeat(4, 1)
    score = evaluate(cmd, [.38,.505,.38,.38], [16,1,16,16], [31.5,19,31.5,31.5],
                     [15.5,18,15.5,15.5], [112,86,112,86], [12,57,12,12],
                     [[1,1],[1,0],[1,0],[1,1]])
    value = score.credit - score.cost
    assert score.cost[0] < .02
    assert value[0] - value[1] > 1.5 and value[0] - value[2] > .35
    assert value[0] - value[3] > .1
    assert score.style[0] > .95 and score.style[1] < .4
    assert score.logs["height_error_m"][1] > .12
    # Moving low steps must keep full single-support credit.
    cmd[:, 0] = .15
    moving = evaluate(cmd, [.38]*4, [16]*4, [33]*4, [17]*4, [112]*4, [15]*4, [[1,0]]*4)
    assert moving.cost.max() < .02 and moving.style.min() > .95


def test_pd_target_is_bounded_without_blocking_the_crouch():
    x = torch.tensor([-.57, -.12, .27, 1.])
    torch.testing.assert_close(post.waist_target(x), torch.tensor([-.314,-.12,.27,.314]))


def test_reference_reset_uses_measured_transition_height_without_editing_experts():
    old = torch.tensor([[.28,0.,0.,.64,0.], [.50,0.,0.,.64,0.], [0.,.3,0.,.64,2.]])
    updated = post.reference_commands(old, torch.tensor([.53,.635,.635]))
    assert old[0, 3] > .63
    torch.testing.assert_close(updated[:, 3], torch.tensor([.53,.64,.64]))
    torch.testing.assert_close(updated[:, [0,1,2,4]], old[:, [0,1,2,4]])


def test_v1_torch_and_numpy_observations_append_the_same_signed_error():
    from che_lab.core.embodiment import get_embodiment_spec
    from che_lab.core.obs_builder import build_obs_posture_5d_np, build_obs_torch, get_policy_obs_dim
    spec = get_embodiment_spec("x2")
    q = torch.tensor(spec.default_active_pos)
    z = torch.zeros(3)
    cmd = torch.tensor([0.,0.,0.,.38,1.])
    old = build_obs_posture_5d_np(spec, z.numpy(), z.numpy(), .505, cmd.numpy(),
                                  q.numpy(), q.numpy(), q.numpy())
    new = build_obs_posture_5d_np(spec, z.numpy(), z.numpy(), .505, cmd.numpy(),
                                  q.numpy(), q.numpy(), q.numpy(), height_error=True)
    batched = build_obs_torch(spec, "posture_5d", z[None], z[None], q[None], q[None], q[None],
                              torch.tensor([.505]), cmd[None], height_error=True)
    assert get_policy_obs_dim(spec, "posture_5d", height_error=True) == len(new) == 102
    assert get_policy_obs_dim(spec, "posture_5d") == len(old) == 101
    torch.testing.assert_close(batched[0], torch.from_numpy(new))
    torch.testing.assert_close(batched[0, :-1], torch.from_numpy(old))
    assert abs(float(new[-1]) - 1.25) < 1e-5


def test_posture_cost_and_style_gate_reach_actual_walking_reward():
    from che_lab.core.walking_reward import WalkingReward
    n = 4
    cmd = torch.tensor([[.5,0,0,.64,0], [.5,0,0,.64,0], [0,0,0,.38,1], [0,0,0,.38,1]])
    height = [.63, .63, .38, .505]
    contact = [[1,1]] * n
    terms = evaluate(cmd, height, [0,-12,16,1], [0,-30,31,19], [0,-18,15,18],
                     [43,43,112,86], [0,-21,12,54], contact)
    g = WalkingReward(n, "cpu", .02)
    pos = torch.zeros(n, 3)
    pos[:, 2] = torch.tensor(height)
    feet = torch.tensor([[[0.,.12,.073],[0.,-.12,.073]]]).repeat(n,1,1)
    z = torch.zeros(n)
    for _ in range(25):
        reward, logs = g.task(cmd, z, pos, z, z, feet, feet * 0, torch.full((n,2),160.),
                              z, z, posture=terms)
    assert reward[0] > reward[1] + 1. and reward[2] > reward[3] + 1.5
    assert logs["style_gate"][0] <= .051  # still no bonus for freezing on a walk command
    assert logs["style_gate"][2] > .95 and logs["style_gate"][3] < .4
    assert logs["side_back_deg"].isfinite()
