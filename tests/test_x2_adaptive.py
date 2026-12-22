"""End-to-end recovery curriculum and success-only action anchors."""
import numpy as np
import pytest
import torch

from che_lab.core import x2_transfer
from rsl_rl_amp.algorithms import nav_learning


def schedule(n=20):
    assert hasattr(x2_transfer, "AdaptiveImpacts")
    s = x2_transfer.AdaptiveImpacts(n, "cpu", 331)
    s.reset(torch.arange(n))
    return s


def test_paired_beam_goals_and_fixed_4096_mix():
    s = schedule(4096)
    assert s.group.bincount().tolist() == [1638, 819, 819, 410, 410]
    layout = s.layout()
    assert layout.shape == (4096, 5)
    np.testing.assert_array_equal(layout[s.group == 3], layout[s.group == 4])
    assert layout[:, 1].min() < 0 < layout[:, 1].max()
    assert (layout[:, 1] == 0).any()
    assert all(p.count == 0 for p in s.plans if p.kind in ("open", "beam"))
    for _ in range(100):
        s.step(torch.full((4096,), .49))
    assert not s.fired[s.group >= 3].any()
    assert s.fired[s.group < 3].all()
    assert (s.count[s.group == 2] == 2).all()


def test_separate_promotion_failure_and_restart():
    s = schedule(128)
    original = s.active.clone()
    for _ in range(40):
        s.observe(torch.ones(128, dtype=torch.bool), s.group != 1, s.group == 0, original)
    stats = s.advance()
    assert stats["lateral_level"] == 2 and stats["diagonal_level"] == stats["repeat_level"] == 1
    assert (s.active == original).all()
    assert 4 in original.tolist()
    state = s.state_dict()
    other = schedule(128)
    other.load_state_dict(state)
    ids = torch.arange(128)
    for sched in [s, other]:
        sched.reset(ids)
        assert (sched.active[sched.group == 0] >= 2).all()
        for _ in range(25):
            sched.observe(sched.group == 0, sched.group == 0, sched.group < 0, sched.active)
        assert sched.advance()["lateral_level"] == 1
    assert s.plans == other.plans


def test_adaptive_credits_only_two_seconds_after_last_expected_hit():
    s = schedule()
    i = int((s.group == 2).nonzero()[0])
    stable = torch.ones(20, dtype=torch.bool)
    d = torch.ones(20)
    s.count[i] = 1
    for count in (1, 2):
        s.count[i] = count
        for t in range(100):
            s.since[i] = t
            s.reward(stable, d, d+.3)
            assert bool(s.credited[i]) == (count == 2 and t == 99)
    assert s.credited.sum() == 1


def test_dynamic_balance_uses_support_and_momentum():
    assert hasattr(x2_transfer, "lateral_risk")
    y = torch.tensor([[-.10, .10]] * 4)
    support = torch.tensor([[1, 1], [1, 1], [1, 0], [0, 0]], dtype=torch.bool)
    miss = x2_transfer.lateral_risk(torch.zeros(4), torch.tensor([0., 1., 0., 0.]),
                                    torch.full((4,), .55), y, support)
    assert miss.isfinite().all() and miss[0] == 0 and miss[1] > 0 and miss[2] > 0 and miss[3] > 0


def test_hard_samples_cover_both_sides_and_a_shallow_squat_cannot_skip_an_impact():
    s = schedule(512)
    for g in range(3):
        hard = (s.group == g) & (s.active == 4)
        assert (s.vectors[hard, 0, 1] > 0).any() and (s.vectors[hard, 0, 1] < 0).any()
    high = torch.full((512,), .54)
    assert not s.step(high, torch.zeros(512, dtype=torch.bool)).any()
    fired = s.step(high, torch.ones(512, dtype=torch.bool))
    assert torch.equal(fired, s.group < 3)
    assert not s.step(high, torch.ones_like(fired)).any()


def test_bc_schedule_is_independent_of_truth_and_caps_actor_gradient():
    assert hasattr(nav_learning, "bc_cap")
    assert [nav_learning.bc_cap(i, 3000) for i in (0, 300, 600, 900, 3000)] == pytest.approx([.2, .1, .05, 0, 0])
    p = torch.tensor([1., 2.], requires_grad=True)
    q = torch.tensor([1.], requires_grad=True)
    opt = torch.optim.SGD([p,q], lr=1.)
    loss = 3*p[0]+4*p[1]+100*q.sum()
    nav_learning.anchored_step(loss, 500*p[1], [p], opt, 1000., .1)
    torch.testing.assert_close(p, torch.tensor([-2., -2.5]))
    torch.testing.assert_close(q, torch.tensor([-99.]))


def test_success_filter_excludes_all_pushed_failed_and_post_reset_frames():
    assert hasattr(nav_learning, "demo_indices")
    groups = torch.tensor([0, 1, 2, 3, 4, 3, 4])
    success = torch.tensor([1, 1, 1, 1, 1, 0, 0], dtype=torch.bool)
    end = torch.tensor([20, 20, 20, 8, 3, 20, 20])
    t, i = nav_learning.demo_indices(groups, success, end, torch.tensor([2, 7, 12]), 64)
    assert set(zip(t.tolist(), i.tolist())) == {(0,3), (1,3), (0,4)}
    with pytest.raises(ValueError, match="successful"):
        nav_learning.demo_indices(groups, ~torch.ones_like(success), end, torch.tensor([2,7,12]), 64)


def test_adaptive_ppo_real_network_resume_and_release(tmp_path):
    """Exercise collection, BC/PPO/AMP, reset, and resume with synthetic observations."""
    from types import SimpleNamespace
    from rsl_rl_amp.modules.nav_gtrxl import GoalVisualStudent
    from rsl_rl_amp.modules.amp_discriminator import AMPDiscriminator

    class Streams:
        device, num_envs, max_episode_length = "cpu", 20, 14
        cfg = SimpleNamespace(depth_delay=2, truth_steps=0)
        active_action_scale = torch.ones(1, 29)
        adaptive = schedule()

        def reset(self):
            self.common_step_counter = 0
            self.adaptive.reset(torch.arange(20))
            return self.obs(), {}

        def obs(self):
            tick = self.common_step_counter
            x = torch.zeros(20, 103)
            x[:, 94:96] = torch.tensor([3.-tick/50, 1.])
            return dict(policy=x, stamp=torch.full((20,), max(-1, (tick-2)//5*5)),
                        depth=torch.ones(20, 2, 48, 64), privileged=torch.ones(20, 10),
                        oracle=torch.full_like(x, torch.nan), amp=torch.zeros(20, 87))

        def step(self, action):
            self.common_step_counter += 1
            z = torch.zeros(20)
            done = z == (self.common_step_counter % 14)
            m = dict(success=done, distance=z, slip=z, contacts=z, waist_limit=z, impact=done,
                     recovered=done, push_count=done.long(), impact_level=self.adaptive.active.clone())
            return self.obs(), action[:, 0], done, done & False, dict(nav=m)

    torch.manual_seed(9)
    cfg = SimpleNamespace(algorithm=SimpleNamespace(
        learning_rate=1.e-5, gamma=.99, lam=.95, num_learning_epochs=1, num_mini_batches=2,
        clip_param=.2, entropy_coef=.001, value_loss_coef=.5, max_grad_norm=1.),
        amp_reward_coef=.5, amp_discr_hidden_dims=[16], amp_task_reward_lerp=.8,
        max_iterations=5, num_steps_per_env=12)
    snapshot = dict(discriminator_state_dict=AMPDiscriminator(522, .5, [16], "cpu").state_dict(),
                    amp_normalizer=SimpleNamespace(mean=np.zeros(261), var=np.ones(261), epsilon=.001, clip_obs=5))
    bank = SimpleNamespace(observation_dim=261, motion_files=range(38), history_offsets=(8, 4, 0),
                           sample_batch=lambda n: (torch.zeros(n, 261), torch.ones(n, 261)),
                           build_transition=lambda x, y: (x, y))
    policy = GoalVisualStudent()
    before = policy.scene.weight.detach().clone()
    rl = nav_learning.NavPPO(Streams(), policy, bank, snapshot, cfg)
    assert len(rl.demos[0]) == 8  # four successful lanes, two saved frames each
    stats = rl.iteration()
    assert stats["truth_weight"] == 0 and 0 < stats["bc_ratio"] <= .20001
    assert np.isfinite(stats["loss"]) and not torch.equal(before, policy.scene.weight)
    torch.save(rl.adaptive_state(), tmp_path / "progress.pt")
    saved = torch.load(tmp_path / "progress.pt", weights_only=True)
    rl = nav_learning.NavPPO(Streams(), policy, bank, snapshot, cfg, adaptive_state=saved)
    assert rl.iteration()["bc_cap"] == pytest.approx(.05)
    assert rl.demos is None
    stats = rl.iteration()
    assert stats["bc_ratio"] == stats["bc_cap"] == stats["truth_weight"] == 0
    assert stats["episodes"] == 20
