"""CPU contracts. No IsaacLab or simulated successes are assumed by these tests."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for pkg in ("che_lab", "beyondAMP", "rsl_rl_amp"):
    sys.path.insert(0, str(ROOT / "source" / pkg))

from che_lab.core.embodiment import get_embodiment_spec
from che_lab.core.x2_corridor import MixedMeter, route_name
from che_lab.core.x2_nav import TASK, course_layout
from rsl_rl_amp.algorithms.nav_learning import initialize_goal, visual_preview
from rsl_rl_amp.modules import nav_gtrxl as nav
from rsl_rl_amp.runners import nav_runner
from rsl_rl_amp.storage.nav_sequence import Recorder


def forbidden(*args, **kwargs):
    raise AssertionError("A rule-based navigation function reached the student")


def test_balance_calibration_updates_only_trainable_weights_and_rejects_missing_depth():
    from rsl_rl_amp.algorithms.nav_calibration import calibrate_balance
    torch.manual_seed(21)
    model = nav.GoalVisualStudent()
    teacher = nav.mlp(104, 29)
    sensor = torch.rand(4, 2, 48, 64)
    sensor[:, 1] = 1.
    before = {key: value.clone() for key, value in model.state_dict().items()}
    with pytest.raises(ValueError, match="depth"):
        calibrate_balance(model, teacher, torch.zeros_like(sensor))
    with pytest.raises(ValueError, match="GoalVisualStudent"):
        calibrate_balance(nav.EndToEndStudent(), teacher, sensor)
    info = calibrate_balance(model, teacher, sensor)
    assert info["noisy_rmse_after"] < info["noisy_rmse_before"]
    changed = {key for key, value in model.state_dict().items() if not torch.equal(value, before[key])}
    assert changed == {"visual.weight", "decode.weight", "scene.weight"}
    assert all(p.requires_grad and torch.isfinite(p).all() for p in model.parameters())
    reloaded = nav.navigation_model(dict(model=model.state_dict()))
    reloaded.load_state_dict(model.state_dict())
    assert isinstance(reloaded, nav.GoalVisualStudent)
    img = sensor.requires_grad_()
    state = torch.zeros(4, 103)
    state[:, 94:96] = torch.tensor([3., 1.])
    _, _, first = reloaded(state, img, torch.zeros(4, dtype=torch.long), reloaded.initial(4))
    state = state.clone()
    state[:, 94] -= 1.3
    state.requires_grad_()
    action, _, _ = reloaded(state, None, first.stamp, first)
    action.square().mean().backward()
    assert img.grad[:, 0].norm() > 0 and state.grad[:, :6].norm() > 0
    assert model.state_dict().keys() == before.keys()
    model.load_state_dict(before)
    assert calibrate_balance(model, teacher, sensor.detach()) == info
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, reloaded.state_dict()[key])


def test_goal_visual_reference_is_causal_and_resets_independently(monkeypatch):
    model = nav.GoalVisualStudent()
    for name in ("beam_view", "door_view", "table_view", "course_steering", "ankle_brake", "crouch_recovery"):
        monkeypatch.setattr(nav, name, forbidden)
    obs = torch.zeros(2, 103)
    obs[:, 94:97] = torch.tensor([3., .96, .28])
    img = torch.rand(2, 2, 48, 64, requires_grad=True)
    stamps = torch.tensor([0, -1])
    _, _, memory = model(obs, img, stamps, model.initial(2))
    assert memory._fields == ("cache", "length", "feature", "stamp", "reference")
    assert memory.reference[0].any() and not memory.reference[1].any()
    later = obs.clone()
    later[:, 94] -= .5
    action, _, updated = model(later, img * 0, stamps + 5, memory)
    torch.testing.assert_close(updated.reference[0], memory.reference[0])
    assert updated.reference[1].any()
    action.sum().backward()
    assert img.grad[0].norm() > 0
    reset = updated.reset(torch.tensor([True, False]))
    assert not reset.reference[0].any()
    torch.testing.assert_close(reset.reference[1], updated.reference[1])
    assert isinstance(nav.navigation_model(dict(model=model.state_dict())), nav.GoalVisualStudent)


def test_single_policy_no_planner_and_gradient_from_joints_to_pixels(monkeypatch):
    torch.manual_seed(12)
    model = nav.EndToEndStudent.transfer(nav.RobustStudent())
    assert all(p.requires_grad for p in model.parameters())
    assert isinstance(nav.navigation_model(dict(model=model.state_dict())), nav.EndToEndStudent)
    assert not any(k in model.state_dict() for k in ("post_lead", "centers", "steering", "ankles", "hips"))
    for name in ("beam_view", "beam_fraction", "door_features", "door_view", "table_view",
                 "course_steering", "ankle_brake", "crouch_recovery"):
        monkeypatch.setattr(nav, name, forbidden)
    obs = torch.randn(2, 103, requires_grad=True)
    frame = torch.rand(2, 2, 48, 64, requires_grad=True)
    stamp = torch.zeros(2, dtype=torch.long)
    action, value, memory = model(obs, frame, stamp, model.initial(2))
    assert memory._fields == ("cache", "length", "feature", "stamp")
    assert action.shape == (2, 29) and value.shape == (2,)
    action.square().mean().backward()
    assert frame.grad[:, 0].norm() > 0 and obs.grad[:, 94:97].norm() > 0
    assert model.layers[0].relative.grad is not None
    assert model.encoder[0].weight.grad.norm() > 0
    repeated, _, unchanged = model(obs, frame * 0, stamp, memory)
    torch.testing.assert_close(repeated, action)
    assert unchanged.length.tolist() == [1, 1]
    reset = memory.reset(torch.tensor([True, False]))
    assert reset.stamp.tolist() == [-1, 0] and reset.length.tolist() == [0, 1]
    assert not reset.cache[0].any() and not reset.feature[0].any()
    torch.testing.assert_close(reset.cache[1], memory.cache[1])
    masked, _, _ = model(obs, frame * 0, stamp, model.initial(2))
    assert not torch.equal(masked, action)


@torch.no_grad()
def test_end_to_end_stream_replay_after_partial_reset():
    model = nav.EndToEndStudent()
    recorder = Recorder(1)
    memory = model.initial(2)
    expected = []
    for t in range(14):
        stamp = torch.tensor([((t-1)//5)*5 if t else -1] * 2)
        if 8 <= t < 11:
            stamp[0] = -1
        obs = dict(policy=torch.randn(2, 103), depth=torch.rand(2, 2, 48, 64), stamp=stamp)
        image = recorder.record(obs, t)
        action, _, memory = model(obs["policy"], image, stamp, memory)
        expected.append(action)
        done = torch.tensor([t == 7, False])
        memory = memory.reset(done)
        recorder.finish_step(done)
    seq = recorder.sequence()
    state = model.initial(2)
    ids = torch.arange(2)
    for start, end in ((0, 5), (5, 9), (9, 14)):
        actions, _, state = seq.slice(start, end, ids).replay(model, state.detach())
        torch.testing.assert_close(actions, torch.stack(expected[start:end]))
    torch.testing.assert_close(state, memory)


def test_goal_bootstrap_uses_only_successful_prefixes():
    torch.manual_seed(17)
    model = nav.EndToEndStudent()
    obs = torch.zeros(32, 2, 103)
    obs[:, 0, 94] = torch.linspace(3., 0., 32)
    obs[:, 0, 95] = 1.
    labels = torch.zeros(32, 2, 29)
    labels[:, 1] = float("nan")
    labels[29:, 0] = float("nan")
    metrics = initialize_goal(model, obs, labels, torch.tensor([29, 0]), torch.ones(1, 29))
    assert metrics["samples"] == 29 and metrics["after"] < metrics["before"]
    with pytest.raises(ValueError, match="No successful"):
        initialize_goal(model, obs, labels, torch.tensor([0, 0]), torch.ones(1, 29))


def test_no_preview_loss_from_stale_failed_or_cross_episode_labels():
    model = nav.EndToEndStudent()
    head = torch.nn.Linear(model.width, 29)
    recorder = Recorder(1)
    for t in range(40):
        obs = dict(policy=torch.randn(2, 103), depth=torch.rand(2, 2, 48, 64),
                   stamp=torch.tensor([-1, -1] if not t else [0 if t < 11 else 10, 0]))
        recorder.record(obs, t)
        recorder.finish_step(torch.tensor([t == 32, False]))
    targets = torch.full((40, 2, 29), float("nan"))
    targets[26, 0] = 1.  # fresh t=1 only. t=6 stale, t=11 target beyond the first episode.
    loss = visual_preview(model, head, recorder.sequence(), targets, torch.tensor([33, 0]), 2)
    assert 0. < loss < 3. and model.encoder[0].weight.grad.norm() > 0
    assert model.actor[0].weight.grad is None


def test_varied_straight_goals_keep_the_reference_and_eval_is_unchanged():
    goals = course_layout("straight", 12, 7, distill=True)
    assert goals[0, 0] == 3. and len(set(goals[:, 0])) > 5
    assert not goals[:, 1:].any()
    assert (course_layout("straight", 12, 7)[:, 0] == 3.).all()


def test_offset_beam_layout_controls_share_goals_and_have_both_turns():
    pairs = course_layout("beam", 12, 21817, distill=True, offset_beam=True)
    assert (pairs[::2] == pairs[1::2]).all()
    assert pairs[:, 1].min() < 0 < pairs[:, 1].max()
    assert (pairs[::2] == course_layout("beam", 6, 21817, offset_beam=True)).all()
    assert (course_layout("beam", 6, 21817)[:, 1] == 0).all()


def test_reference_samples_use_first_fresh_frame_per_accepted_stream():
    from rsl_rl_amp.algorithms.nav_calibration import reference_samples
    recorder = Recorder(1)
    for t in range(8):
        stamps = [0 if t >= 1 else -1, 5 if t >= 6 else -1, 0, -1]
        recorder.record(dict(policy=torch.full((4, 103), float(t)), stamp=torch.tensor(stamps),
                             depth=torch.full((4, 2, 48, 64), float(t))), t)
        recorder.finish_step(torch.zeros(4, dtype=torch.bool))
    ids, states, images = reference_samples(recorder.sequence(), torch.tensor([5, 8, 0, 7]))
    assert ids.tolist() == [0, 1]
    assert states[:, 0].tolist() == images[:, 0, 0, 0].tolist() == [1, 6]
    with pytest.raises(ValueError, match="accepted"):
        reference_samples(recorder.sequence(), torch.zeros(4, dtype=torch.long))


def test_mixed_training_layout_resets_only_one_stream():
    layout = torch.tensor(course_layout("mixed", 2, 7))
    meter = MixedMeter(layout, .12)
    meter.prepare_routes(7)
    meter.stage[1] = 2
    untouched = layout[1].clone()
    routes = set()
    for _ in range(12):
        meter.reset(torch.tensor([0]))
        routes.add(route_name(layout[0].tolist()))
        reference = MixedMeter(layout, .12)
        torch.testing.assert_close(meter.order, reference.order)
        torch.testing.assert_close(meter.count, reference.count)
    assert len(routes) == 12 and meter.stage.tolist() == [0, 2]
    torch.testing.assert_close(layout[1], untouched)


def test_select_by_completion_and_collision_before_distance():
    base = dict(checkpoint="first", successes=2, unsafe=0, accepted=1, mean_error_m=.21)
    choices = [dict(base, successes=1, mean_error_m=.1), dict(base, unsafe=1, mean_error_m=.08), base]
    assert nav_runner.select_checkpoint(choices) is base


def test_selection_counts_only_confirmed_recovery_when_push_is_requested():
    passed = dict(status="success", accepted=True, error_m=.12)
    rows = [passed, dict(passed, post_push_success=True), dict(passed, post_push_success=None),
            dict(passed, post_push_success=False), dict(passed, open_lane=True, post_push_success=None)]
    metrics = nav_runner.selection_metrics(rows, "student.pt")
    assert metrics["successes"] == metrics["accepted"] == 3
    assert metrics["trials"] == 5


class TensorEnv:
    """Deliberately deterministic recorder fixture. No dynamics or real performance."""
    device = "cpu"
    num_envs = 2
    max_episode_length = 16
    robot_spec = get_embodiment_spec("x2", 29)
    active_action_scale = torch.tensor(robot_spec.active_action_scale)[None]
    perturb = None
    cfg = SimpleNamespace(course="straight", head_pitch=-.3, depth_delay=1, observation_space=103,
                          blind=False, dynamics="off", brake_at=.62)

    def reset(self):
        self.common_step_counter = 0
        return self.obs(), {}

    def obs(self):
        t = self.common_step_counter
        state = torch.zeros(2, 103)
        state[:, 94] = 3. - t / 6.
        state[:, 95] = 1.
        return dict(policy=state, stamp=torch.full((2,), ((t-1)//5)*5 if t else -1),
                    depth=torch.ones(2, 2, 48, 64))

    def step(self, action):
        assert torch.isfinite(action).all() and action.shape == (2, 29)
        self.common_step_counter += 1
        done = torch.tensor([self.common_step_counter == 14, self.common_step_counter == 16])
        zero = torch.zeros(2)
        stats = dict(success=done & torch.tensor([True, False]), fallen=done & torch.tensor([False, True]),
                     distance=zero, speed=zero, slip=zero, contacts=zero, waist_limit=zero, held=zero)
        return self.obs(), zero, done, done & False, dict(nav=stats)


def test_training_driver_distills_resumes_evaluates_without_expert(tmp_path, monkeypatch):
    torch.manual_seed(19)
    env = TensorEnv()
    expert = tmp_path / "expert.pt"
    meta = dict(task=TASK, course="mixed", head_pitch=-.3, joints=env.robot_spec.active_joint_names)
    torch.save(dict(meta=meta, model=nav.RobustStudent().state_dict()), expert)
    cfg = SimpleNamespace(device="cpu", seed=19, max_iterations=1, num_steps_per_env=8,
                          save_interval=1, algorithm=SimpleNamespace(learning_rate=1.e-5))
    args = SimpleNamespace(nav_stage="distill", end_to_end=True, resume_ckpt=None,
                           nav_early_return=False, nav_video=False, nav_expert=expert)
    monkeypatch.setattr(nav_runner, "load_teacher", forbidden)
    nav_runner.run_navigation(env, cfg, args, tmp_path)
    chosen = torch.load(tmp_path / "selected.pt", weights_only=True)
    assert chosen["meta"]["end_to_end"] and "brake_at" not in chosen["meta"]
    assert json.loads((tmp_path / "selected.json").read_text())["successes"] == 1
    assert (tmp_path / "expert_episodes.csv").is_file()
    assert (tmp_path / "selection.csv").is_file()
    assert (tmp_path / "student_trace.pt").is_file()
    args.resume_ckpt = tmp_path / "distill_1.pt"
    resume = tmp_path / "resume"
    resume.mkdir()
    nav_runner.run_navigation(env, cfg, args, resume)
    saved = torch.load(resume / "distill_2.pt", weights_only=True)
    assert saved["iteration"] == 2 and saved["optimizer"]["state"]
    args.nav_stage, args.nav_expert = "eval", None
    monkeypatch.setattr(nav_runner, "load_expert", forbidden)
    nav_runner.run_navigation(env, cfg, args, resume)
    args.resume_ckpt = expert
    with pytest.raises(ValueError, match="Expected an EndToEndStudent"):
        nav_runner.run_navigation(env, cfg, args, resume)
