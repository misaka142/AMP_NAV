"""X2 impulse profiles, simulated time and scoring. No IsaacLab dependency."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

for pkg in ("che_lab", "beyondAMP", "rsl_rl_amp"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source" / pkg))

from che_lab.core.x2_transfer import ImpactSchedule, PushRecovery, sample_impacts


def test_balanced_mix_changes_each_episode_without_touching_global_rng():
    before = torch.random.get_rng_state()
    for episode in (0, 1, 11):
        plans = [sample_impacts("challenge", 200+i, episode) for i in range(8)]
        assert {p.kind for p in plans} == {"moderate", "lateral", "diagonal", "repeat"}
        for kind in {p.kind for p in plans}:
            left, right = [p for p in plans if p.kind == kind]
            assert left.first[1] * right.first[1] < 0
            for p in (left, right):
                if kind == "lateral":
                    assert p.first[0] == 0 and .45 <= abs(p.first[1]) <= .67
                if kind == "diagonal":
                    assert all(p.first) and .40 <= np.linalg.norm(p.first) <= .56
                assert (p.count == 2) == (kind == "repeat")
    assert sample_impacts("warmup", 212, 0) == sample_impacts("warmup", 212, 0)
    assert sample_impacts("warmup", 212, 0) != sample_impacts("warmup", 212, 1)
    assert torch.equal(before, torch.random.get_rng_state())
    with pytest.raises(ValueError):
        sample_impacts("unknown", 0, 0)


def test_double_hit_fires_during_recovery_and_isolated_resets_match_single_stream():
    schedule = ImpactSchedule("repeat", 2, "cpu", 410)
    schedule.reset(torch.arange(2))
    a, b = schedule.plans
    assert b == sample_impacts("repeat", 411, 0)
    for _ in range(50):
        assert not schedule.step(torch.full((2,), .65)).any()
    events = []
    for t in range(120):
        h = .48 if t < b.delay else .59
        trigger = schedule.step(torch.tensor([.65, h]))
        assert not trigger[0]
        if trigger[1]:
            events.append((t, schedule.velocity[1].tolist()))
        if t == b.delay:
            schedule.reset(torch.tensor([0]))
            assert schedule.plans[0] != a and schedule.plans[1] == b
    assert [t for t, v in events] == [b.delay-1, b.delay-1+b.interval]
    np.testing.assert_allclose([v for t, v in events], [b.first, b.second], rtol=1.e-6)
    assert schedule.count.tolist() == [0, 2]
    schedule.reset(torch.tensor([1]))
    assert schedule.count.tolist() == [0, 0] and not schedule.fired.any()


def test_two_pushes_require_a_new_stable_advance_after_the_last():
    meter = PushRecovery(expected=2)
    meter.start(2., tick=22)
    for _ in range(25):
        meter.step(True, 1.7)
    assert not meter.report(True)["post_push_success"]
    meter.start(1.7, tick=47)
    assert meter.report(True)["recovery_progress_s"] is None
    for _ in range(16):
        meter.step(True, 1.61)
    assert not meter.report(True)["post_push_success"]
    meter.step(False, 1.4)
    for _ in range(15):
        meter.step(True, 1.4)
    report = meter.report(True)
    assert report["post_push_success"] and not meter.report(False)["post_push_success"]
    assert report["push_ticks"] == [22, 47] and report["rebalanced_at_s"] == .64
    assert report["push_count"] == report["expected_pushes"] == 2
    assert report["recovery_progress_s"] == .64


def test_impact_reward_no_farming_and_no_first_hit_credit_after_second():
    sched = ImpactSchedule("repeat", 1, "cpu", 5)
    sched.reset(torch.arange(1))
    plan = sched.plans[0]
    rewards = []
    for t in range(plan.delay + plan.interval + 70):
        sched.step(torch.tensor([.48]))
        age = t - (plan.delay + plan.interval - 1)
        distance = 3. if age < 0 else 2.7
        reward = sched.reward(torch.tensor([age != 1]), torch.tensor([distance]),
                              torch.tensor([3. if age <= 0 else 2.7]))
        rewards.append(float(reward))
    assert sum(r > 0 for r in rewards) == 1
    assert rewards[plan.delay + plan.interval] < 0
    assert rewards[-1] == 0 and rewards[0] == 0
    sched.reset(torch.arange(1))
    assert not sched.credited.any()


def test_isaac_episode_replay_matches_mujoco_meter_and_never_credits_missing_hit():
    from rsl_rl_amp.runners.nav_runner import push_metrics
    plan = sample_impacts("repeat", 86482)
    counts = [0]*20 + [1]*plan.interval + [2]*40
    distances = [3.]*20 + [2.7]*plan.interval + [2.4]*40
    stable = [True]*len(counts)
    stable[-20] = False
    report = push_metrics(counts, stable, distances, True, plan)
    assert report["post_push_success"] and report["rebalanced_at_s"] == .72
    assert report["push_ticks"] == [20, 20+plan.interval]
    assert report["second_push_velocity"] == plan.second
    missing = push_metrics(counts[:-40], stable[:-40], distances[:-40], True, plan)
    assert not missing["post_push_success"]
    assert not push_metrics(counts, stable, distances, False, plan)["post_push_success"]


def test_single_hit_never_repeats_and_does_not_leak_after_a_partial_reset():
    sched = ImpactSchedule("lateral", 2, "cpu", 105)
    sched.reset(torch.arange(2))
    for _ in range(90):
        sched.step(torch.full((2,), .48))
        sched.reward(torch.ones(2, dtype=torch.bool), torch.ones(2), torch.full((2,), 1.5))
    assert sched.credited.all() and sched.count.tolist() == [1, 1]
    sched.reset(torch.tensor([1]))
    assert sched.credited.tolist() == [True, False]
    assert sched.count.tolist() == [1, 0] and sched.origin.tolist() == [1.5, 0.]
