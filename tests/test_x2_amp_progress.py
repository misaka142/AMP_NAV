"""CPU regressions for the X2 standstill / hopping local optima."""
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for pkg in ("che_lab", "beyondAMP", "rsl_rl_amp"):
    sys.path.insert(0, str(ROOT / "source" / pkg))

from che_lab.core.walking_reward import WalkingReward
from rsl_rl_amp.modules.amp_discriminator import AMPDiscriminator


def test_double_support_has_grace_and_only_expires_on_move_commands():
    g = WalkingReward(2, "cpu", .02)
    cmd = torch.tensor([[.5, 0., 0., .64, 0.], [0., 0., 0., .64, 0.]])
    pos = torch.tensor([[[0., .12, .073], [0., -.12, .073]]]).repeat(2, 1, 1)
    z = torch.zeros(2)
    for i in range(45):
        r, _ = g.step(cmd, z, pos, pos * 0, torch.full((2, 2), 160.), z, z)
        if i == 6:
            assert r.tolist() == [0., 0.]
    assert r[0] < -.1 and r[1] == 0
    g.reset(torch.tensor([0]))
    r, _ = g.step(cmd, z, pos, pos * 0, torch.full((2, 2), 160.), z, z)
    assert r[0] == 0


def test_progress_rejects_rocking_sliding_and_hops_but_allows_standing():
    # Forward, still, rocking, sliding, hopping, idle, reverse, rotated left.
    n = 8
    g = WalkingReward(n, "cpu", .02)
    cmd = torch.tensor([[.5, 0., 0., .64, 0.]]).repeat(n, 1)
    cmd[5, 0] = 0
    cmd[6, 0] = -.2
    cmd[7] = torch.tensor([0., .3, 0., .64, 2.])
    yaw = torch.zeros(n)
    yaw[7] = torch.pi / 2
    z = torch.zeros(n)
    scores = []
    for i in range(100):
        x = torch.tensor([.5, 0, 0, .5, .5, 0, -.2, -.3]) * (.02 * i)
        x[2] = .02 * torch.sin(torch.tensor(i * torch.pi / 10))
        root = torch.stack([x, z, z + .64], -1)
        pos = torch.tensor([[[0., .12, .073], [0., -.12, .073]]]).repeat(n, 1, 1)
        vel = torch.zeros_like(pos)
        f = torch.full((n, 2), 160.)
        vel[3, :, 0] = .5
        if i % 10 < 5:
            f[4] = 0
        if i % 20 < 15:
            k = i // 20 % 2
            for j, direction in ((0, 1.), (6, -1.), (7, -1.)):
                f[j, k] = 0
                pos[j, k, 2] += .03
                vel[j, k, 0] = direction * .6
        reward, metrics = g.task(cmd, yaw, root, z, z, pos, vel, f, z, z)
        if i >= 50:
            scores.append(reward)
            assert metrics["style_gate"][1:3].max() <= .11
    mean = torch.stack(scores).mean(0)
    assert mean[[0, 6, 7]].min() > mean[1:5].max() + 1
    assert mean[1] < .35 and mean[5] > 1
    assert metrics["style_gate"][[0, 6, 7]].min() > .8
    assert metrics["style_gate"][3:5].max() < .35
    g.reset(torch.tensor([0]))
    root[0, :2] = 200
    root[6, 0] -= .2 * .02  # unaffected environment advances another control tick
    _, metrics = g.task(cmd, yaw, root, z, z, pos, vel, f, z, z)
    assert metrics["along_mps"][0] == 0
    torch.testing.assert_close(metrics["along_mps"][6], torch.tensor(.2))


def test_amp_weight_does_not_broadcast_across_envs_or_scale_task():
    d = AMPDiscriminator(4, 2., [4], "cpu", .5)
    for p in d.parameters():
        p.data.zero_()
    x = torch.zeros(3, 2)
    r, _, amp = d.predict_amp_reward(x, x, torch.ones(3), style_weight=torch.tensor([0., .1, 1.]))
    torch.testing.assert_close(amp, torch.tensor([0., .15, 1.5]))
    torch.testing.assert_close(r, .5 + .5 * amp)


def test_repeated_swing_without_progress_and_single_foot_skating():
    # Even valid-looking leg motions must not replace progression of the pelvis.
    g = WalkingReward(2, "cpu", .02)
    cmd = torch.tensor([[.5, 0., 0., .64, 0.]]).repeat(2, 1)
    z = torch.zeros(2)
    scores = []
    for i in range(80):
        root = torch.tensor([[0., 0., .64], [.01 * i, 0., .64]])
        pos = torch.tensor([[[0., .12, .073], [0., -.12, .073]]]).repeat(2, 1, 1)
        vel = torch.zeros_like(pos)
        f = torch.full((2, 2), 160.)
        if i % 20 < 16:
            foot = (i // 20) % 2
            f[0, foot] = 0
            pos[0, foot, 2] += .03
            vel[0, foot, 0] = .6
        f[1, 0] = 0
        vel[1, 1, 0] = .5
        score, m = g.task(cmd, z, root, z, z, pos, vel, f, z, z)
        if i >= 40:
            scores.append(score)
    assert torch.stack(scores).mean(0)[0] < .55
    assert m["style_gate"][1] < .30


def test_history_is_per_env_and_excludes_resets():
    from rsl_rl_amp.modules.amp_discriminator import AMPHistory
    history = AMPHistory(torch.zeros(2, 1), (8, 4, 0))
    for i in range(1, 19):
        stack, valid = history.advance(torch.full((2, 1), float(i)), torch.tensor([0, i == 9]))
        assert valid.tolist() == [i >= 9, i == 18]
        if i == 10:
            assert stack.tolist() == [[2., 6., 10.], [9., 9., 10.]]
    assert stack[1].tolist() == [10., 14., 18.]


def test_temporal_experts_share_foot_convention_and_never_cross_clips():
    import numpy as np
    from types import SimpleNamespace
    from beyondAMP.motion.motion_dataset import MotionDatasetCfg
    from che_lab.core.embodiment import get_embodiment_spec
    from che_lab.core.x2_amp import X2MotionDataset, foot_features, X2_TERMS

    spec = get_embodiment_spec("x2")
    files = sorted((ROOT / "data/motions/x2_ultra").glob("*.npz"))
    body_names = list(np.load(files[0])["body_names"])[::-1]
    joints = list(spec.active_joint_names)[::-1]
    robot = SimpleNamespace(
        joint_names=joints, body_names=body_names,
        data=SimpleNamespace(default_joint_pos=torch.tensor(spec.default_active_pos[::-1].copy()[None])),
        find_joints=lambda names, preserve_order: ([joints.index(n) for n in names], names),
        find_bodies=lambda names, preserve_order: ([body_names.index(n) for n in names], names),
    )
    cfg = MotionDatasetCfg(motion_files=list(map(str, files)), body_names=list(spec.foot_body_names),
                           amp_obs_terms=X2_TERMS, anchor_name="pelvis", joint_names=list(spec.active_joint_names))
    ds = X2MotionDataset(cfg, SimpleNamespace(scene={"robot": robot}))
    a, b = ds.build_transition(ds.index_t, ds.index_tp1)
    assert a.shape == b.shape == (sum(n - 9 for n in ds._traj_lengths), 261)
    assert torch.isfinite(a).all() and ds.observation_dim == 261
    assert torch.equal(a[0].view(3, 87), ds.frames[[0, 4, 8]])
    assert torch.equal(b[0].view(3, 87), ds.frames[[1, 5, 9]])
    begin = 0
    for length in ds._traj_lengths:
        ids = ds.index_t[(ds.index_t >= begin) & (ds.index_t < begin + length)]
        assert (ids.min(), ids.max()) == (begin + 8, begin + length - 2)
        begin += length
    # A positive 90-degree world yaw must not change heading-frame foot observations.
    xyz = torch.tensor([[[.1, .12, .073], [-.1, -.12, .14]]])
    v = torch.tensor([[[0., 0., 0.], [1., 0., .1]]])
    center = torch.tensor([[0., 0., .64]])
    rot = torch.tensor([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    ref = foot_features(center, torch.zeros(1), xyz, v)
    offset = torch.tensor([[10., 20., 0.]])
    other = foot_features(center + offset, torch.tensor([torch.pi / 2]), xyz @ rot + offset, v @ rot)
    torch.testing.assert_close(ref, other, atol=2e-6, rtol=0)
    assert ref[0, -2:].tolist() == [1., 0.]
    assert torch.all(ds.frames[:, -2:].amax(1) > .95)
    assert (ds.reset_commands[:, 4].long() == ds.posture_ids).all()
    _check_rollout(ds)


def _check_rollout(ds):
    """Exercise the actual AMP runner on CPU including an auto-reset in one stream."""
    from tempfile import TemporaryDirectory
    from rsl_rl_amp.runners.amp_on_policy_runner import AMPOnPolicyRunner

    class Env:
        motion_dataset = ds
        num_obs = num_privileged_obs = 3
        num_actions = 2
        num_envs = 4
        dof_pos_limits = torch.zeros(1, 2, 2)
        tick = 0

        def get_observations(self):
            return torch.ones(4, 3)

        get_privileged_observations = get_observations

        def get_amp_observations(self):
            return ds.frames[self.tick].repeat(4, 1)

        def reset(self):
            return self.get_observations(), {}

        def step(self, actions, not_amp):
            self.tick += 1
            done = torch.tensor([self.tick == 11, False, False, False])
            ids = torch.where(done)[0]
            obs = self.get_observations()
            return (obs, obs, torch.ones(4), done.long(), {"amp_style_weight": torch.ones(4)},
                    ids, self.get_amp_observations()[ids])

    cfg = dict(algorithm=dict(class_name="AMPPPO", amp_replay_buffer_size=128),
               policy=dict(class_name="ActorCritic", actor_hidden_dims=[16], critic_hidden_dims=[16]),
               amp_data={}, amp_reward_coef=2., amp_task_reward_lerp=.5, amp_discr_hidden_dims=[16],
               amp_min_normalized_std=.02, num_steps_per_env=24, save_interval=200)
    with TemporaryDirectory() as folder:
        runner = AMPOnPolicyRunner(Env(), cfg, log_dir=folder, device="cpu")
        assert runner.alg.discriminator.input_dim == 522
        old = Path(folder) / "legacy.pt"
        torch.save({"discriminator_state_dict": {"trunk.0.weight": torch.zeros(16, 142)}}, old)
        with pytest.raises(ValueError, match="142.*522"):
            runner.load(old)
        runner.learn(1)
        runner.writer.close()
        buf = runner.alg.amp_storage
        assert buf.num_samples == 4 * 16 - 9
        assert torch.equal(buf.states[0], ds.frames[[0, 4, 8]].flatten())
        assert torch.equal(buf.next_states[0], ds.frames[[1, 5, 9]].flatten())
        assert all(torch.isfinite(p).all() for p in runner.alg.discriminator.parameters())
