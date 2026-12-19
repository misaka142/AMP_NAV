"""Regression tests for synchronized hopping and AMP discriminator scaling."""
from pathlib import Path
import sys

import numpy as np
import torch

for package in ("che_lab", "beyondAMP", "rsl_rl_amp"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source" / package))

from che_lab.core.walking_reward import WalkingReward
from rsl_rl_amp.algorithms.amp_ppo.amp_ppo import AMPPPO
from rsl_rl_amp.modules import ActorCritic
from rsl_rl_amp.modules.amp_discriminator import AMPDiscriminator
from rsl_rl_amp.utils.utils import Normalizer


def test_amp_update_uses_raw_statistics_and_consistent_grad_penalty():
    class Expert:
        def feed_forward_generator(self, num_mini_batch, mini_batch_size):
            for _ in range(num_mini_batch):
                yield torch.full((mini_batch_size, 2), 24.), torch.full((mini_batch_size, 2), 25.)

    norm = Normalizer(2)
    norm.update(np.array([[8., 8.], [12., 12.]]))
    expected = Normalizer(2)
    expected.update(np.array([[8., 8.], [12., 12.]]))
    expected.update(np.full((8, 2), 16.))
    expected.update(np.full((8, 2), 24.))
    disc = AMPDiscriminator(4, 1., [8], "cpu")
    # The trunk sees policy, expert, and then expert again for the gradient penalty.
    seen = []
    disc.trunk.register_forward_pre_hook(lambda _, args: seen.append(args[0].detach().clone()))
    ac = ActorCritic(3, 3, 1, actor_hidden_dims=[8], critic_hidden_dims=[8])
    alg = AMPPPO(ac, disc, Expert(), norm, amp_replay_buffer_size=16)
    alg.init_storage(4, 2, [3], [3], [1])
    obs = torch.zeros(4, 3)
    with torch.inference_mode():
        for _ in range(2):
            alg.act(obs, obs, torch.full((4, 2), 16.))
            alg.process_env_step(torch.ones(4), torch.zeros(4, dtype=torch.long), {}, torch.full((4, 2), 17.))
        alg.compute_returns(obs)
    assert np.isfinite(alg.update()).all()
    np.testing.assert_allclose(norm.mean, expected.mean)
    np.testing.assert_allclose(norm.var, expected.var)
    torch.testing.assert_close(seen[1], seen[2])


def test_walking_beats_hopping_sliding_and_same_foot_tapping():
    # Same speed command and height, with different contact sequences.
    n = 7
    gait = WalkingReward(n, "cpu", 0.02)
    cmd = torch.tensor([[.5, 0, 0, .64, 0.]]).repeat(n, 1)
    cmd[6, 0] = 0.
    score = torch.zeros(n)
    steps = torch.zeros(n)
    for i in range(100):
        p = torch.tensor([[[0., .135, .073], [0., -.135, .073]]]).repeat(n, 1, 1)
        v = torch.zeros_like(p)
        f = torch.full((n, 2), 180.)
        # Walk, hop, slide, repeat left, static, over-wide slide, stand command
        v[[2, 5], :, 0] = .5
        p[5, :, 1] *= 3.
        if i % 25 <= 18:
            for row, foot in [(0, (i // 25) % 2), (3, 0), (6, (i // 25) % 2)]:
                p[row, foot, 0] += .02 * (i % 25)
                if i % 25 == 18:
                    continue
                f[row, foot] = 0.
                p[row, foot, 2] += .04
                v[row, foot, 0] = 1.
        if i % 20 < 4:
            f[1] = 0.
        reward, metrics = gait.step(cmd, torch.zeros(n), p, v, f, torch.zeros(n), torch.zeros(n))
        score += reward
        steps += metrics["step"]
    assert steps.tolist() == [4, 0, 0, 1, 0, 0, 0]
    assert score[0] > score[3] > score[4] > score[1]
    assert score[4] > score[2] > score[5]
    assert score[6] <= 0.


def test_side_step_rotated_frame_partial_reset_and_invalid_swings():
    gait = WalkingReward(6, "cpu", 0.02)
    # Heading +90 degrees means a leftward command is world -X.
    cmd = torch.tensor([[0., .3, 0., .64, 2.]]).repeat(6, 1)
    yaw = torch.full((6,), torch.pi / 2)
    for i in range(17):
        p = torch.tensor([[[-.14, 0., .073], [.14, 0., .073]]]).repeat(6, 1, 1)
        f = torch.full((6, 2), 180.)
        if i < 16:
            f[:, 0] = 0.
            p[:, 0, 2] += .022
            p[2, 0, 2] -= .022  # no clearance
            if i == 12:
                f[5, 1] = 0.  # hopping interrupts the step
                gait.reset(torch.tensor([1]))
        p[:, 0, 0] -= i * .009
        p[3, 0, 0] += i * .018  # backwards
        p[4, 0, 0] += i * .009  # no travel
        _, metrics = gait.step(cmd, yaw, p, torch.zeros_like(p), f, torch.zeros(6), torch.zeros(6))
    assert metrics["step"].tolist() == [1, 0, 0, 0, 0, 0]


def test_flight_followed_by_staggered_landings_is_not_a_step():
    gait = WalkingReward(1, "cpu", 0.02)
    cmd = torch.tensor([[.5, 0., 0., .64, 0.]])
    for i in range(20):
        p = torch.tensor([[[i * .02, .14, .11], [0., -.14, .073]]])
        f = torch.tensor([[180. if i == 19 else 0., 180. if i >= 3 else 0.]])
        _, metrics = gait.step(cmd, torch.zeros(1), p, torch.zeros_like(p), f, torch.zeros(1), torch.zeros(1))
    assert not metrics["step"].item()
