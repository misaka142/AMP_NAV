"""CPU tests for the IsaacLab-free parts of CHE-X2-Nav-GTrXL-v0."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for pkg in ("che_lab", "beyondAMP", "rsl_rl_amp"):
    sys.path.insert(0, str(ROOT / "source" / pkg))

from che_lab.core.nav_teacher import load_teacher
from che_lab.core.x2_nav import (
    CAMERA, STATE_DIM, Approach, DepthStream, HeadCamera, StopMeter, applied_action,
    depth_channels, student_state,
)
from rsl_rl_amp.modules.nav_gtrxl import NavGTrXL
from rsl_rl_amp.storage.nav_sequence import Recorder
from rsl_rl_amp.algorithms.nav_learning import NavPPO, gae, imitate


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_depth_mask_mm_padding_and_camera_center():
    z = torch.full((1, 40, 64), 3.)
    z[0, 0, :5] = torch.tensor([0., float("inf"), float("nan"), .12, 8.])
    image = depth_channels(z)
    assert image.shape == (1, 2, 48, 64)
    assert torch.isfinite(image).all()
    assert not image[:, :, :4].any() and not image[:, :, -4:].any()
    assert not image[0, :, 4, :5].any()
    assert image[0, :, 4, 5].tolist() == [.5, 1.]
    assert CAMERA.letterbox()[2] == (32., 32., 31.5, 23.5)
    cam = HeadCamera(128, 80, 64., 64., 63.5, 39.5)
    assert cam.letterbox()[2] == CAMERA.letterbox()[2]
    mm = torch.full((1, 80, 128), 3000, dtype=torch.uint16)
    torch.testing.assert_close(depth_channels(mm, cam, millimeters=True), depth_channels(torch.full_like(z, 3.)))
    with pytest.raises(ValueError):
        depth_channels(mm)


def test_delay_dropout_and_pending_reset():
    stream = DepthStream(2, "cpu", delay=2, dropout=0., holes=0.)
    frame = torch.ones(2, 40, 64)
    assert stream.update(0, frame).tolist() == [-1., -1.]
    stream.reset([0])
    torch.testing.assert_close(stream.update(2), torch.tensor([-1., .04]))
    assert stream.stamp.tolist() == [-1, 0]
    stream.update(5, frame * 0.)
    stream.update(7)
    assert stream.stamp.tolist() == [-1, 0]
    stream.dropout = 1.
    stream.update(10, frame)
    stream.update(12)
    assert stream.stamp.tolist() == [-1, 0]


def test_goal_and_odometry_transform_and_waist_limits():
    omega = torch.ones(1, 3)
    q = torch.arange(29).float()[None, :]
    pose = torch.tensor([[1., 2., torch.pi / 2]])
    previous = torch.tensor([[0., 2., -3 * torch.pi / 2]])
    x = student_state(omega, -omega, torch.tensor([.64]), q, -q, q * .1,
                      torch.tensor([[4., 2.]]), pose, previous, torch.tensor([.08]))
    assert x.shape == (1, STATE_DIM)
    torch.testing.assert_close(x[0, 7:36], q[0])
    torch.testing.assert_close(x[0, 94:], torch.tensor([3., 0., -1., 0., -1., 0., .08]), atol=1e-6, rtol=0)
    scale = torch.full((1, 29), .25)
    y = applied_action(q, scale)
    assert y.max() == 6
    torch.testing.assert_close(y[0, 12:15] * .25, torch.tensor([.35, .24, .314]))


def test_brake_latches_and_is_per_env():
    plan = Approach(2, "cpu")
    plan.advance(torch.tensor([.4, 1.]))
    for _ in range(79):
        plan.advance(torch.tensor([.9, 2.]))
    assert plan.commands()[:, 0].tolist() == [0., .5]
    plan.reset([0])
    assert plan.commands()[0, 0] == .5


def test_stopping_requires_full_window_and_uninterrupted_hold():
    m = StopMeter(3, "cpu")
    z = torch.zeros(3)
    dist = z + .27
    for t in range(159):
        # Oscillation must not cancel. Interrupt the second hold for a single tick.
        vel = torch.zeros(3, 2)
        vel[2, 0] = (-1) ** t * .08
        dist[1] = .29 if t == 120 else .27
        _, success = m.update(dist, vel, z, z == 0, z > 0)
        if t < 158:
            assert not success.any()
    assert success.tolist() == [True, False, False]
    assert m.held.tolist() == [150, 38, 0]
    assert not m.update(dist, vel, z, z == 0, z > 0)[1].any()
    m.reset([1])
    assert m.held.tolist() == [151, 0, 0]


def trace(model, steps=55):
    rec = Recorder(1)
    mem = model.initial(2)
    means = []
    for t in range(steps):
        stamps = torch.full((2,), t - 1 - ((t - 1) % 5) if t else -1)
        if 11 <= t <= 15:
            stamps[1] = 5  # delivered at tick 6, captured at tick 5
        if 24 <= t <= 25:
            stamps[0] = -1
        obs = dict(policy=torch.randn(2, STATE_DIM), stamp=stamps, depth=torch.randn(2, 2, 48, 64))
        frame = rec.record(obs, t)
        mu, _, mem = model(obs["policy"], frame, stamps, mem)
        means.append(mu)
        done = torch.tensor([t == 23, False])
        rec.finish_step(done)
        mem = mem.reset(done)
    return rec.sequence(), torch.stack(means), mem


@torch.no_grad()
def test_streaming_equals_replayed_chunks_with_reset_and_repeat():
    torch.manual_seed(31)
    model = NavGTrXL().eval()
    seq, online, final = trace(model)
    assert len(seq.frames) == 11 and final.length.tolist() == [6, 10]
    ids = torch.arange(2)
    a, _, memory = seq.slice(0, 50, ids).replay(model, model.initial(2))
    b, _, memory = seq.slice(50, 55, ids).replay(model, memory.detach())
    torch.testing.assert_close(torch.cat([a, b]), online)
    for actual, expected in zip(memory, final):
        torch.testing.assert_close(actual, expected)
    # Clearing the history of the reset stream cannot affect the survivor.
    segment = seq.slice(24, 55, torch.tensor([0]))
    mu, _, _ = segment.replay(model, model.initial(1))
    torch.testing.assert_close(mu[:, 0], online[24:, 0], atol=2e-6, rtol=1e-5)


def test_imitation_backprop_and_failed_stream_exclusion():
    net = NavGTrXL()
    with torch.no_grad():
        seq, target, _ = trace(net, 12)
    target[:, 1] = float("nan")
    opt = torch.optim.Adam(net.parameters(), lr=.0001)
    old = net.encoder[0].weight.detach().clone()
    loss = imitate(net, opt, seq, target + .1, torch.tensor([12, 0]), torch.full((1, 29), .25), steps=6)
    assert 0 < loss < 1 and not torch.equal(old, net.encoder[0].weight)
    assert opt.state[net.encoder[0].weight]["step"].item() == 1
    with pytest.raises(ValueError, match="No successful"):
        imitate(net, opt, seq, target, torch.zeros(2).long(), torch.ones(29))


def test_no_bootstrap_across_episode_boundary():
    r = torch.tensor([[1., 2.], [1., 3.]])
    done = torch.tensor([[True, False], [False, True]])
    adv = gae(r, r * 0, done, torch.ones(2), 1., 1.)
    assert adv.tolist() == [[1., 5.], [2., 3.]]


def test_course_fit_preserves_feedback_and_rejects_failed_episodes():
    from rsl_rl_amp.modules.nav_gtrxl import WalkStopStudent, mlp
    torch.manual_seed(8)
    model = WalkStopStudent()
    teacher = mlp(104, 29)
    forward = torch.linspace(-.12, 3., 400)
    obs = torch.zeros(400, 2, STATE_DIM + 2)
    obs[:, :, 6] = .64
    obs[:, :, 94] = forward.abs()[:, None]
    obs[:, :, 95] = forward.sign()[:, None]
    obs[:, :, -2] = .06
    cmd = torch.zeros(400, 2, 5)
    cmd[:, 0, 0] = ((forward + .05) / .65).clamp(0., 1.) * .5
    cmd[:, 0, 3] = .64
    cmd[:, 1] = float("nan")
    model.fit_course(teacher, obs, cmd, torch.tensor([400, 0]))
    assert not any(p.requires_grad for p in model.actor.parameters())
    assert model.actor[0].weight.isfinite().all()
    x = torch.zeros(2, 104)
    x[:, 6] = x[:, 10] = .64
    x[:, 11] = 1.
    x[:, 102] = .06
    x[1, 7] = .5
    action, _, _ = model(obs[[0, -1], 0], None, None, model.initial(2))
    torch.testing.assert_close(action, teacher(x), rtol=1e-4, atol=2e-5)


def test_value_fitting_cannot_rewrite_visual_policy_features():
    from rsl_rl_amp.modules.nav_gtrxl import WalkStopStudent
    m = WalkStopStudent()
    obs = torch.randn(2, STATE_DIM + 2)
    with torch.no_grad():
        m.adaptation.weight.normal_(std=.01)
    mu, value, _ = m(obs, torch.rand(2, 2, 48, 64), torch.zeros(2, dtype=torch.long), m.initial(2))
    value.sum().backward(retain_graph=True)
    assert m.critic[0].weight.grad is not None
    assert m.encoder[0].weight.grad is None
    mu.square().mean().backward()
    assert m.encoder[0].weight.grad.norm() > 0


class TinyEnv:
    """Tensor interface stub for optimizer/recording tests only. No simulated dynamics."""
    num_envs = 2
    device = "cpu"
    max_episode_length = 20
    cfg = SimpleNamespace(depth_delay=1)
    active_action_scale = torch.full((1, 29), .25)

    def reset(self):
        self.common_step_counter = 0
        return self.obs(), {}

    def obs(self):
        t = self.common_step_counter
        stamp = ((t-1)//5)*5 if t else -1
        return dict(policy=torch.randn(2, STATE_DIM), amp=torch.randn(2, 87),
                    depth=torch.ones(2, 2, 48, 64), stamp=torch.full((2,), stamp))

    def teacher_observation(self):
        return torch.full((2, 104), self.common_step_counter / 100.)

    def step(self, action):
        self.common_step_counter += 1
        t = self.common_step_counter
        done = torch.tensor([t == 15, t == 20])
        z = torch.zeros(2)
        metrics = dict(success=done & torch.tensor([True, False]), fallen=done & torch.tensor([False, True]),
                       distance=z + .1, speed=z, slip=z, contacts=z + 2, waist_limit=z, held=z)
        return self.obs(), z + .1, done, done & False, {"nav": metrics}


@pytest.mark.parametrize("learned", [False, "EndToEndStudent", "GoalVisualStudent"])
def test_real_teacher_labels_and_student_ppo_update(tmp_path, learned):
    import numpy as np
    from beyondAMP.motion.motion_dataset import MotionDatasetCfg
    from che_lab.core.embodiment import get_embodiment_spec
    from che_lab.core.x2_amp import X2MotionDataset, X2_TERMS
    from rsl_rl_amp.runners.nav_runner import episodes
    path = ROOT / "outputs/x2_posture_v2_2500/model_2500.pt"
    if not path.is_file():
        pytest.skip("Archived teacher not installed")
    teacher, snapshot = load_teacher(path)
    assert not any(p.requires_grad for p in teacher.parameters())
    env = TinyEnv()
    seq, labels, lengths, commands = episodes(env, tmp_path, teacher=teacher)
    torch.testing.assert_close(commands[3], torch.full((2, 4), .03))
    assert lengths.tolist() == [15, 0] and len(seq.frames) == 4
    expected = applied_action(teacher(torch.full((2, 104), .03)), env.active_action_scale)
    torch.testing.assert_close(labels[3], expected)
    if learned:
        from rsl_rl_amp.modules import nav_gtrxl
        model = getattr(nav_gtrxl, learned)()
        original = env.obs

        def navigation_obs():
            obs = original()
            obs["policy"] = torch.cat((obs["policy"], torch.zeros(2, 2)), 1)
            return obs

        env.obs = navigation_obs
    else:
        model = NavGTrXL()
        model.warm_start(teacher)
    algo = SimpleNamespace(learning_rate=1e-4, gamma=.99, lam=.95, num_mini_batches=2, num_learning_epochs=1,
                           clip_param=.2, value_loss_coef=1., entropy_coef=.001, max_grad_norm=1.)
    cfg = SimpleNamespace(algorithm=algo, amp_reward_coef=2.4, amp_discr_hidden_dims=[256, 256],
                          amp_task_reward_lerp=.5, num_steps_per_env=50)
    files = sorted((ROOT / "data/motions/x2_ultra_v4").glob("*.npz"))
    if not files:
        pytest.skip("V4 motion bank not installed")
    spec = get_embodiment_spec("x2", 29)
    with np.load(files[0]) as sample:
        bodies = list(sample["body_names"])
    joints = list(spec.active_joint_names)
    robot = SimpleNamespace(
        body_names=bodies, joint_names=joints,
        data=SimpleNamespace(default_joint_pos=torch.tensor(spec.default_active_pos[None])),
        find_joints=lambda names, preserve_order: ([joints.index(k) for k in names], names),
        find_bodies=lambda names, preserve_order: ([bodies.index(k) for k in names], names),
    )
    env.scene = {"robot": robot}
    motions = MotionDatasetCfg(motion_files=list(map(str, files)), body_names=list(spec.foot_body_names),
                               amp_obs_terms=X2_TERMS, anchor_name="pelvis", joint_names=joints)
    bank = X2MotionDataset(motions, env)
    ppo = NavPPO(env, model, bank, snapshot, cfg)
    old = model.actor[0].weight.detach().clone()
    stats = ppo.iteration()
    assert stats["episodes"] == 2 and stats["successes"] == 1
    assert torch.isfinite(torch.tensor(list(stats.values()))).all()
    assert stats["discriminator"] > 0 and not torch.equal(old, model.actor[0].weight)
    if learned == "GoalVisualStudent":
        # Exercise PPO telemetry with real schedules and tensor-only fixture motion.
        from che_lab.core.x2_transfer import ImpactSchedule
        schedule = ImpactSchedule("repeat", 2, "cpu", 86480)
        schedule.reset(torch.arange(2))
        step = env.step

        def disturbed_step(action):
            obs, task, _, _, info = step(action)
            hit = schedule.step(torch.full((2,), .49))
            done = torch.full((2,), env.common_step_counter == 120)
            stable = torch.ones_like(done)
            dist = torch.full((2,), 3. - env.common_step_counter * .01)
            task += schedule.reward(stable, dist, dist + .01)
            info["nav"].update(success=done, distance=dist, impact=hit, push_count=schedule.count.clone(),
                               recovered=schedule.credited.clone())
            return obs, task, done, done & False, info

        env.step = disturbed_step
        cfg.num_steps_per_env = 120
        ppo = NavPPO(env, model, bank, snapshot, cfg)
        stats = ppo.iteration()
        assert stats["impulses"] == 4 and stats["second_hits"] == 2
        assert stats["recovered_finishes"] == 2 and np.isfinite(stats["loss"])

        # The first zero-guidance rollout must have a fresh reference token.
        def measured():
            obs = navigation_obs()
            obs["oracle"] = torch.full_like(obs["policy"], .5)
            obs["privileged"] = torch.rand(2, 10)
            return obs

        env.obs = measured
        env.step = step
        env.cfg = SimpleNamespace(depth_delay=1, truth_steps=1)
        cfg.num_steps_per_env = 10
        ppo = NavPPO(env, model, bank, snapshot, cfg)
        initial = ppo.value.residual[0].weight.detach().clone()
        assert ppo.iteration()["truth_weight"] == 1.
        assert not torch.equal(ppo.value.residual[0].weight, initial)
        stats = ppo.iteration()
        assert stats["truth_weight"] == 0. and stats["estimator_iteration"] == 2
        assert env.common_step_counter == 10 and torch.isfinite(ppo.memory.cache).all()
