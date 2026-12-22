"""IsaacLab first-course driver for the X2 head-depth navigation task."""
import csv
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

from che_lab.core.nav_teacher import TEACHER_SHA, load_amp_snapshot, load_teacher
from che_lab.core.x2_door import DOOR_WIDTH
from che_lab.core.x2_corridor import MIXED_WIDTH, milestones, route_name
from che_lab.core.x2_transfer import PROFILES, ImpactSchedule, PushRecovery
from che_lab.core.x2_amp import X2MotionDataset
from che_lab.core.x2_nav import CAMERA, DT, TASK, VISION_PERIOD, applied_action
from rsl_rl_amp.algorithms.nav_learning import NavPPO, PREVIEW_STEPS, PREVIEW_WEIGHT, imitate, initialize_goal
from rsl_rl_amp.algorithms.nav_calibration import fit_reference, reference_samples
from rsl_rl_amp.modules.nav_gtrxl import (
    BeamStudent, CorridorStudent, CourseStudent, DoorStudent, EndToEndStudent, GoalVisualStudent, RobustStudent,
    navigation_model,
)
from rsl_rl_amp.storage.nav_sequence import Recorder


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def push_metrics(counts, stable, distances, completed, plan=None):
    """Score the first episode only, including both impulses if requested."""
    meter = PushRecovery(expected=plan.count if plan else 1)
    prev = 0
    for t, (count, ok, distance) in enumerate(zip(counts, stable, distances)):
        if count > prev:
            meter.start(distances[max(0, t-1)], tick=t)
        prev = count
        meter.step(ok, distance)
    result = meter.report(completed)
    result["push_tick"] = meter.push_ticks[0] if meter.push_ticks else ""
    if plan:
        result.update(push_kind=plan.kind, push_x=plan.first[0], push_y=plan.first[1],
                      delay_ticks=plan.delay, interval_ticks=plan.interval,
                      second_push_velocity=plan.second if plan.interval else None)
    return result


@torch.no_grad()
def episodes(env, output, *, teacher=None, model=None, video=False, demonstrate=False):
    """One first episode per stream. Ignore auto-reset tails in both metrics and training."""
    teaching = teacher is not None
    name = "expert" if demonstrate else "teacher" if teaching else "student"
    impacts = isinstance(getattr(env, "push", None), ImpactSchedule)
    if impacts:
        # Final evaluation uses the same plans as a standalone eval with the same seed.
        env.push.episodes = [0] * env.num_envs
    obs, _ = env.reset()
    plans = list(env.push.plans) if impacts else None
    n = env.num_envs
    track = env.cfg.viewer.env_index if video else 0
    memory = None if teaching else model.initial(n)
    recorder = Recorder(env.cfg.depth_delay)
    labels, metrics, commands = [], [], []
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    start = env.common_step_counter
    frames = []
    layouts = env.layout.cpu().tolist() if hasattr(env, "layout") else None
    open_lanes = env.open_lane.tolist() if hasattr(env, "open_lane") else [False] * n
    decisions = []
    beam_samples = []
    door_samples = []
    corridor_samples = []
    pushed = []
    for t in range(env.max_episode_length):
        tick = env.common_step_counter
        image = recorder.record(obs, tick)
        if teaching:
            teacher_obs = env.teacher_observation()
            commands.append(teacher_obs[:, 7:11].clone())
            action = teacher(teacher_obs)
        else:
            action, _, memory = model(obs["policy"], image, obs["stamp"], memory)
            if hasattr(memory, "landmark"):
                decisions.append(memory.landmark[:, 0].clone())
        action = applied_action(action, env.active_action_scale)
        if video and t % VISION_PERIOD == 0 and alive[track]:
            frames.append(env.render().copy())
        labels.append(action)
        obs, _, term, timeout, info = env.step(action)
        done = term | timeout
        recorder.finish_step(done)
        m = info["nav"]
        if "pushed" in m:
            pushed.append(torch.stack((m.get("push_count", m["pushed"]), m["balanced"]), 1))
        if "stage" in m:
            corridor_samples.append(torch.cat((m["xyz"], torch.stack(
                (m["yaw"], m["stage"], m["early"]), 1)), 1))
        if "rear" in m:
            door_samples.append(torch.stack([m[k] for k in
                ("yaw", "lateral", "rear", "entered", "cleared", "early")], 1))
        if "head_top" in m:
            beam_samples.append(torch.stack([m[k] for k in
                ("pelvis", "head_top", "shoulder", "torso", "entered", "cleared")], 1))
        metrics.append(torch.stack([alive, m["success"], m["fallen"], m["distance"], m["speed"],
                                    m["slip"], m["contacts"], m["waist_limit"], m["held"],
                                    m.get("collision", torch.zeros_like(alive)),
                                    m.get("clearance", torch.full_like(m["distance"], float("inf")))], 1))
        alive = alive & ~done
        if not teaching:
            memory = memory.reset(done)
        if not alive.any():
            break

    seq = recorder.sequence()
    actions = torch.stack(labels)
    data = torch.stack(metrics)
    lengths = data[:, :, 0].sum(0).long()
    sides = torch.stack(decisions).cpu() if decisions else None
    beam_data = torch.stack(beam_samples).cpu() if beam_samples else None
    door_data = torch.stack(door_samples).cpu() if door_samples else None
    corridor_data = torch.stack(corridor_samples).cpu() if corridor_samples else None
    push_data = torch.stack(pushed).cpu() if pushed else None
    rows = []
    for i, length in enumerate(lengths.tolist()):
        episode = data[:length, i].cpu()
        final = episode[-1]
        status = "collision" if final[9] else "success" if final[1] else "fall" if final[2] else "timeout"
        stamps = seq.stamp[:length, i]
        age = torch.arange(length, device=stamps.device) + start - stamps
        valid = (stamps >= 0) & (age >= 0) & (age <= 2 * VISION_PERIOD)
        slip = float(episode[:, 5].mean())
        peak = float(episode[:, 4].max())
        coverage = float(valid.float().mean())
        accepted = status == "success" and slip < .25 and peak < 1.2 and coverage > .9
        rows.append(dict(env=i, episode=0, status=status, steps=length, error_m=float(final[3]),
                         held_s=round(float(final[8]) * DT, 3), peak_mps=peak, mean_slip=slip,
                         contacts=float(episode[:, 6].mean()), waist_limit=float(episode[:, 7].mean()),
                         camera_coverage=coverage, accepted=accepted))
        if push_data is not None:
            counts, stable = push_data[:length, i].unbind(1)
            if env.cfg.dynamics != "off":
                rows[-1].update(asdict(env.dynamics[i]))
            rows[-1].update(push_metrics(counts.tolist(), stable.tolist(), episode[:, 3].tolist(),
                                         status == "success", plans[i] if plans else None))
            if impacts:
                rows[-1].update(push_profile=env.push.profile)
                rows[-1]["accepted"] &= rows[-1]["post_push_success"] is True
        if layouts is not None:
            gx, gy, yaw, px, py = layouts[i][:5]
            kind = int(sides[length-1, i]) if sides is not None else None
            rows[-1].update(goal_x=gx, goal_y=gy, start_yaw=yaw)
            if env.cfg.course == "table":
                path = corridor_data[:length, i]
                if path[-1, 5] and status == "timeout":
                    rows[-1]["status"] = "left_passage"
                gap = float(episode[:, 10].min())
                rows[-1].update(table_front=px, table_bottom=py, table_length=layouts[i][5],
                                table_width=layouts[i][6], stage=int(path[-1, 4]),
                                min_head_gap_m=gap if math.isfinite(gap) else "")
            elif corridor_data is not None:
                beam, bottom, door = layouts[i][5:8]
                path = corridor_data[:length, i]
                if path[-1, 5] and status == "timeout":
                    rows[-1]["status"] = "early_turn"
                gap = float(episode[:, 10].min())
                rows[-1].update(beam_x=beam, beam_bottom=bottom, door_x=door, width=DOOR_WIDTH,
                                thickness=env.cfg.door_thickness, post_x=px, post_y=py,
                                stage=int(path[-1, 4]), min_head_gap_m=gap if math.isfinite(gap) else "",
                                  final_x=float(path[-1, 0]), final_y=float(path[-1, 1]))
                if env.cfg.course == "mixed":
                    cy, rx, ry = layouts[i][8:]
                    rows[-1].update(route=route_name(layouts[i]), door_y=cy, repeat_x=rx, repeat_y=ry,
                                    width=MIXED_WIDTH, landmark=kind)
                else:
                    rows[-1].update(milestones(path[:, 4].int().tolist(),
                                               None if sides is None else sides[:length, i].tolist()))
                if i == track:
                    write_csv(output / f"{name}_corridor.csv", [
                        dict(tick=j, x=float(p[0]), y=float(p[1]), height=float(p[2]), yaw=float(p[3]),
                             stage=int(p[4]), landmark=int(sides[j, i]) if sides is not None else None,
                             distance=float(episode[j, 3]),
                             speed=float(episode[j, 4]), held=int(episode[j, 8])) for j, p in enumerate(path)])
            elif door_data is not None:
                profile = door_data[:length, i]
                if profile[-1, 5] and status == "timeout":
                    rows[-1]["status"] = "early_turn"
                entry = profile[:, 3].nonzero()
                exit_ = profile[:, 4].nonzero()
                rows[-1].update(door_x=px, width=DOOR_WIDTH, thickness=env.cfg.door_thickness,
                                landmark=kind, entered=bool(len(entry)), cleared=bool(len(exit_)),
                                entry_tick=int(entry[0, 0]) if len(entry) else "",
                                exit_tick=int(exit_[0, 0]) if len(exit_) else "",
                                final_yaw_rad=float(profile[-1, 0]), final_y=float(profile[-1, 1]))
                if i == track:
                    write_csv(output / f"{name}_door.csv", [
                        dict(tick=j, yaw=float(p[0]), y=float(p[1]), rear_margin=float(p[2]),
                             entered=bool(p[3]), cleared=bool(p[4]),
                             landmark=int(sides[j, i]) if sides is not None else None,
                             distance=float(episode[j, 3]), speed=float(episode[j, 4]), held=int(episode[j, 8]))
                        for j, p in enumerate(profile)])
            elif beam_data is not None:
                profile = beam_data[:length, i]
                overlap = torch.isfinite(episode[:, 10])
                rows[-1].update(beam_x="" if open_lanes[i] else px, beam_bottom="" if open_lanes[i] else py,
                                open_lane=open_lanes[i], landmark=kind,
                                under_beam=bool(profile[-1, 4]), cleared=bool(profile[-1, 5]),
                                min_pelvis_m=float(profile[:, 0].min()), final_pelvis_m=float(profile[-1, 0]),
                                min_head_gap_m=float(episode[:, 10].min()) if overlap.any() else "",
                                max_shoulder_origin_m=float(profile[overlap, 2].max()) if overlap.any() else "",
                                max_torso_origin_m=float(profile[overlap, 3].max()) if overlap.any() else "")
                if i == track:
                    write_csv(output / f"{name}_beam.csv", [
                        dict(tick=j, pelvis=float(p[0]), head_top=float(p[1]), shoulder_origin=float(p[2]),
                             torso_origin=float(p[3]), entered=bool(p[4]), cleared=bool(p[5]),
                             head_gap_m=float(episode[j, 10]) if overlap[j] else "",
                             landmark=int(sides[j, i]) if sides is not None else 0)
                        for j, p in enumerate(profile)])
            else:
                rows[-1].update(post_x=px, post_y=py, bypass=kind,
                                min_link_origin_gap_m=float(episode[:, 10].min()) if px else "")
    write_csv(output / f"{name}_episodes.csv", rows)
    if impacts:
        print(f"[{name}] completed after all pushes="
              f"{sum(r['post_push_success'] is True for r in rows)}/{n}", flush=True)
    if not teaching and not demonstrate:
        # Preserve one unpadded closed-loop stream for independent ONNX parity checks.
        torch.save(seq.trace(actions, track, rows[track]["steps"]), output / "student_trace.pt")
    print(f"[{name}] successes={sum(r['status']=='success' for r in rows)}/{n} "
          f"accepted={sum(r['accepted'] for r in rows)} example={rows[track]}", flush=True)
    if video and frames:
        import imageio_ffmpeg
        h, w = frames[0].shape[:2]
        writer = imageio_ffmpeg.write_frames(str(output / f"{name}.mp4"), (w, h), fps=10)
        writer.send(None)
        try:
            for frame in frames:
                writer.send(frame[:, :, :3].copy().tobytes())
        finally:
            writer.close()
    if not torch.isfinite(seq.state).all() or not torch.isfinite(actions).all():
        raise FloatingPointError("Nonfinite observation or action")
    if teaching or demonstrate:
        accepted = torch.tensor([r["accepted"] for r in rows], device=env.device)
        # Invalid and auto-reset steps remain diagnostic only. An accepted prefix
        # has exactly one episode ID (stream index, episode 0) and a contiguous clock.
        usable = lengths * accepted
        if demonstrate:
            if not accepted.any():
                raise RuntimeError("No acceptable demonstrations. Inspect expert_episodes.csv")
            if any(open_lanes):
                covered = {r["open_lane"] for r in rows if r["accepted"]}
                if covered != {False, True}:
                    raise RuntimeError("Need accepted open and beam demonstrations. Inspect expert_episodes.csv")
            # No expert command, landmark, stage or reward is part of the student input.
            return seq, actions, usable
        torch.save(dict(start_tick=start, dt=DT, states=seq.state, stamps=seq.stamp,
                        episode_ids=torch.arange(n, device=env.device),
                        images=seq.frames, actions=actions, commands=torch.stack(commands),
                        done=seq.done, first_lengths=lengths,
                        accepted_lengths=usable, metrics=data, teacher_sha=TEACHER_SHA),
                   output / "rollout.pt")
        if not accepted.any():
            raise RuntimeError("No acceptable demonstrations. Inspect teacher_episodes.csv and rollout.pt.")
        return seq, actions, usable, torch.stack(commands)
    return rows


def selection_metrics(rows, checkpoint):
    """Choose by closed-loop outcomes, never by the supervised training loss."""
    # Paired empty lanes have no low passage and therefore no crouch-triggered push.
    completed = [r for r in rows if r["status"] == "success" and
                 (r.get("open_lane") or r.get("post_push_success", True))]
    return dict(checkpoint=checkpoint, trials=len(rows),
                successes=len(completed),
                unsafe=sum(r["status"] in ("fall", "collision") for r in rows),
                accepted=sum(r["accepted"] for r in completed),
                mean_error_m=sum(r["error_m"] for r in rows) / len(rows))


def select_checkpoint(candidates):
    return max(candidates, key=lambda r: (r["successes"], -r["unsafe"], r["accepted"], -r["mean_error_m"]))


def load_expert(path, env):
    """Training only. The expert rolls out with its own independent memory."""
    saved = torch.load(path, map_location=env.device, weights_only=True)
    meta = saved["meta"]
    if (meta["task"] != TASK or meta["course"] != "mixed" or
            list(meta["joints"]) != list(env.robot_spec.active_joint_names) or
            meta.get("head_pitch") != env.cfg.head_pitch):
        raise ValueError("Expert task, joint order or camera pose mismatch")
    expert = navigation_model(saved).to(env.device)
    if not isinstance(expert, RobustStudent):
        raise ValueError("Expected a RobustStudent navigation expert")
    expert.load_state_dict(saved["model"])
    return expert.eval().requires_grad_(False)


def run_navigation(env, cfg, args, directory):
    out = Path(directory)
    if torch.device(env.device) != torch.device(cfg.device):
        raise ValueError("Use identical simulation and learning devices for X2 navigation")
    if cfg.max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    stage = args.nav_stage
    distill = stage == "distill"
    use_preview = distill and env.cfg.course not in ("straight", "turn")
    spec = env.robot_spec
    meta = dict(task=TASK, stage=stage, seed=cfg.seed, teacher_sha=TEACHER_SHA,
                course=env.cfg.course, blind=env.cfg.blind, head_pitch=env.cfg.head_pitch,
                camera=asdict(CAMERA), padded_intrinsics=CAMERA.letterbox()[2],
                joints=spec.active_joint_names, action_scale=spec.active_action_scale.tolist(),
                default_position=spec.default_active_pos.tolist(), control_dt=DT, depth_period=VISION_PERIOD,
                depth_delay=env.cfg.depth_delay, brake_at=env.cfg.brake_at,
                normalization="fixed: omega*0.25, qd*0.05, depth_m/6, goal_m")
    if getattr(env.cfg, "estimated_state", False):
        meta.update(estimated_state=True, estimator="x2_leg_imu_v1", truth_steps=env.cfg.truth_steps,
                    asymmetric_critic=stage == "ppo")
    saved = None
    if args.resume_ckpt:
        saved = torch.load(args.resume_ckpt, map_location=env.device, weights_only=True)
        if saved["meta"].get("estimated_state") and not meta.get("estimated_state"):
            raise ValueError("Sensor checkpoints require --estimated_state")
        if saved["meta"]["task"] != TASK:
            raise ValueError("Expected a navigation student checkpoint")
        if saved["meta"].get("inference_only") and stage != "eval":
            raise ValueError("Use the original training checkpoint for resume")
        if args.nav_early_return:
            if "right_margin" not in saved["model"]:
                raise ValueError("Expected the wide-margin CourseStudent")
            saved["model"]["return_window"] = torch.tensor([.67, .72], device=env.device)
    expert = load_expert(args.nav_expert, env) if distill else None
    if distill:
        meta.update(expert_sha256=sha256(Path(args.nav_expert).read_bytes()).hexdigest())
        if use_preview:
            meta.update(preview_steps=PREVIEW_STEPS, preview_weight=PREVIEW_WEIGHT)
    if distill and not saved and env.cfg.course == "beam":
        if env.num_envs < 2:
            raise ValueError("Use at least two paired lanes for the first beam distillation")
        sequence, labels, lengths = episodes(env, out, model=expert, demonstrate=True)
        ids, states, images = reference_samples(sequence, lengths)
        model = fit_reference(expert, states, images, cfg.seed)
        meta.update(reference_streams=ids.tolist())
    elif distill and not saved:
        model = EndToEndStudent.transfer(expert)
    else:
        model = navigation_model(saved).to(env.device)
    if saved:
        model.load_state_dict(saved["model"])
    if stage in ("ppo", "eval") and saved is None:
        raise ValueError("Use --resume_ckpt with a distilled navigation checkpoint")
    learned = isinstance(model, EndToEndStudent)
    adaptive = getattr(env, "adaptive", None)
    if adaptive:
        if not isinstance(model, GoalVisualStudent) or not env.cfg.estimated_state or env.cfg.truth_steps:
            raise ValueError("Adaptive PPO requires a sensor-only GoalVisualStudent")
        if saved["meta"].get("push_profile") == "adaptive" and "adaptive_state" not in saved:
            raise ValueError("Missing adaptive checkpoint state")
        meta.update(bc_schedule="success_only_20_10_0", recovery_seconds=2.,
                    adaptive_counts=adaptive.group.bincount().tolist())
    if (distill or getattr(args, "end_to_end", False)) and not learned:
        raise ValueError("Expected an EndToEndStudent checkpoint. Pass the old teacher via --nav_expert")
    if learned:
        if stage == "bc" or args.nav_early_return:
            raise ValueError("Legacy course fitting and steering do not apply to the end-to-end policy")
        if saved and (saved["meta"]["head_pitch"] != env.cfg.head_pitch or
                      list(saved["meta"]["joints"]) != list(spec.active_joint_names)):
            raise ValueError("Student camera pose or joint order mismatch")
        meta.update(end_to_end=True, resample_mixed=getattr(env.cfg, "resample_mixed", False),
                    offset_beam=getattr(env.cfg, "offset_beam", False),
                    paired_beam=distill and env.cfg.course == "beam" and env.num_envs > 1,
                    varied_goals=distill and env.cfg.course == "straight" and env.num_envs > 1)
        meta.pop("brake_at")
        if saved and not distill and "expert_sha256" in saved["meta"]:
            meta["expert_sha256"] = saved["meta"]["expert_sha256"]
    beam = env.cfg.course == "beam"
    door = env.cfg.course == "door"
    mixed = env.cfg.course == "mixed"
    if env.cfg.course == "table" and not learned and not isinstance(model, RobustStudent):
        raise ValueError("Table navigation requires a mixed RobustStudent checkpoint")
    if env.cfg.dynamics != "off":
        meta.update(dynamics=env.cfg.dynamics, physics=[asdict(p) for p in env.dynamics])
    if isinstance(getattr(env, "push", None), ImpactSchedule):
        meta.update(push_profile=env.push.profile, source_sha256=sha256(Path(args.resume_ckpt).read_bytes()).hexdigest())
        for robot in meta.get("physics", []):
            for key in ("push_x", "push_y", "delay_ticks"):
                robot.pop(key)
    corridor = env.cfg.course in ("corridor", "mixed")
    target = RobustStudent if mixed else CorridorStudent if corridor else DoorStudent if door else BeamStudent if beam else CourseStudent
    upgrade = not learned and env.cfg.course != "straight" and not isinstance(model, target)
    if door or corridor:
        meta.update(door_width=MIXED_WIDTH if mixed else DOOR_WIDTH, door_thickness=env.cfg.door_thickness)
    if env.perturb:
        meta.update(sim2real=env.cfg.sim2real, noise=PROFILES[env.cfg.sim2real],
                    calibration=env.perturb.params.cpu().tolist())
    if env.cfg.course == "corridor" and upgrade and stage == "eval":
        model = CorridorStudent.transfer(model)
    if learned and stage == "ppo":
        # Only AMP statistics and the discriminator are needed. Never run an expert.
        snapshot = load_amp_snapshot(args.teacher_ckpt)
    elif stage not in ("eval", "distill"):
        teacher, snapshot = load_teacher(args.teacher_ckpt, env.device)
        if upgrade:
            model = target.transfer(model, teacher)
            meta.update(source_iteration=saved["iteration"], source_stage=saved["meta"]["stage"])
    meta.update(model_type=type(model).__name__, state_dim=env.cfg.observation_space)
    if args.nav_video:
        meta["video_env"] = env.cfg.viewer.env_index
    if isinstance(model, CourseStudent):
        meta.update(return_window=model.return_window.tolist())
    if args.nav_early_return:
        source = sha256(Path(args.resume_ckpt).read_bytes()).hexdigest()
        meta.update(source_sha256=source, inference_only=True, source_iteration=saved["iteration"])
        torch.save(dict(meta=meta, iteration=saved["iteration"], model=model.state_dict()), out / "course.pt")
    (out / "navigation.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if stage == "eval":
        return episodes(env, out, model=model.eval(), video=args.nav_video)
    if (door or corridor) and upgrade:
        torch.save(dict(meta=dict(meta, inference_only=True), iteration=0, model=model.state_dict()),
                   out / f"{env.cfg.course}_initial.pt")
    if beam and upgrade:
        # Reject unusable geometry before collecting student experience. Never train on failed teacher tails.
        episodes(env, out, teacher=teacher, video=args.nav_video)
        torch.save(dict(meta=dict(meta, inference_only=True), iteration=0, model=model.state_dict()),
                   out / "beam_initial.pt")
    if distill:
        if "reference_streams" not in meta:
            sequence, labels, lengths = episodes(env, out, model=expert, demonstrate=True)
        if not saved and env.cfg.course == "straight":
            metrics = initialize_goal(model, sequence.state, labels, lengths, env.active_action_scale)
            print(f"[nav/initialize_goal] {metrics}", flush=True)
            write_csv(out / "goal_init.csv", [metrics])
        del expert
        # Lower rate on inherited whole-body feedback. All student layers remain trainable.
        body = [*model.actor.parameters(), *model.goal.parameters()]
        context = [p for name, p in model.named_parameters() if not name.startswith(("actor.", "goal."))]
        # Separate training-only head. No future action or privileged field enters the policy.
        preview = torch.nn.Linear(model.width, 29).to(env.device)
        context.extend(preview.parameters())
        lr = cfg.algorithm.learning_rate
        optimizer = torch.optim.Adam([dict(params=body, lr=lr*.05), dict(params=context, lr=lr)])
    elif stage == "bc":
        sequence, labels, lengths, commands = episodes(env, out, teacher=teacher, video=args.nav_video)
        if saved is None:
            model.fit_course(teacher, sequence.state, commands, lengths)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.algorithm.learning_rate)
    else:
        bank = X2MotionDataset(cfg.amp_data, env, device=env.device)
        if saved["meta"]["stage"] in ("bc", "distill", "calibration") or upgrade:
            # Set exploration only at the BC -> PPO transition, never on resume.
            with torch.no_grad():
                model.log_std.fill_(math.log(cfg.policy.init_noise_std))
        rl = NavPPO(env, model, bank, snapshot, cfg, adaptive_state=saved.get("adaptive_state"))
        if adaptive:
            meta.update(bc_horizon=rl.bc_horizon)
        optimizer = rl.opt

    offset = 0
    if saved and saved["meta"]["stage"] == stage and not upgrade:
        if stage == "ppo" and rl.asymmetric and "asymmetric_value" not in saved:
            # Original PPO checkpoint has one parameter group. Keep the new
            # residual group separate while importing Adam moments for the actor.
            group = optimizer.param_groups.pop()
            optimizer.load_state_dict(saved["optimizer"])
            optimizer.add_param_group(group)
        else:
            optimizer.load_state_dict(saved["optimizer"])
        if distill:
            preview.load_state_dict(saved["preview"])
            # The new course may have a different rate from the straight initialization.
            optimizer.param_groups[0]["lr"] = lr * .05
            optimizer.param_groups[1]["lr"] = lr
        offset = saved["iteration"]
        if stage == "ppo":
            rl.disc.load_state_dict(saved["disc"])
            rl.disc_opt.load_state_dict(saved["disc_optimizer"])
            if rl.asymmetric and "asymmetric_value" in saved:
                rl.value.load_state_dict(saved["asymmetric_value"])
                rl.completed = saved["estimator_iteration"]
                old_steps = saved["meta"]["truth_steps"]
                if rl.truth_steps and rl.truth_steps != old_steps:
                    raise ValueError("Do not restart or extend the truth curriculum on resume")
    candidates = []
    if distill:
        # Preserve a fully resumable baseline, including the optimizer. Evaluate
        # in separate folders so the trace always belongs to the named policy.
        base = f"distill_{offset}.pt"
        torch.save(dict(meta=meta, iteration=offset, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        preview=preview.state_dict()), out / base)
        folder = out / f"check_{offset}"
        folder.mkdir(exist_ok=True)
        rows = episodes(env, folder, model=model.eval())
        candidates.append(selection_metrics(rows, base))
    model.train()
    records = []
    for i in range(1, cfg.max_iterations + 1):
        if stage in ("bc", "distill"):
            loss = imitate(model, optimizer, sequence, labels, lengths, env.active_action_scale, cfg.num_steps_per_env,
                           preview=preview if use_preview else None)
            if use_preview:
                loss, future = loss
            stats = dict(mse=loss, accepted=int((lengths > 0).sum()), steps=int(lengths.sum()))
            if use_preview:
                stats.update(preview_mse=future)
        else:
            stats = rl.iteration()
        iteration = offset + i
        records.append(dict(iteration=iteration, **stats))
        print(f"[nav/{stage}] {records[-1]}", flush=True)
        if i == cfg.max_iterations or iteration % cfg.save_interval == 0 or (adaptive and i == 1):
            write_csv(out / "training.csv", records)
            state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), iteration=iteration, meta=meta)
            if distill:
                state.update(preview=preview.state_dict())
            if stage == "ppo":
                state.update(disc=rl.disc.state_dict(), disc_optimizer=rl.disc_opt.state_dict())
                if adaptive:
                    state["adaptive_state"] = rl.adaptive_state()
                if rl.asymmetric:
                    state.update(asymmetric_value=rl.value.state_dict(), estimator_iteration=rl.completed,
                                 last_truth_weight=rl.alpha)
            target_file = out / f"{stage}_{iteration}.pt"
            pending = target_file.with_suffix(".pt.tmp")
            torch.save(state, pending)
            pending.replace(target_file)
            del state
            if distill:
                folder = out / f"check_{iteration}"
                folder.mkdir(exist_ok=True)
                rows = episodes(env, folder, model=model.eval())
                model.train()
                candidates.append(selection_metrics(rows, f"distill_{iteration}.pt"))
                write_csv(out / "selection.csv", candidates)
    if distill:
        choice = select_checkpoint(candidates)
        selected = torch.load(out / choice["checkpoint"], weights_only=True, map_location=env.device)
        model.load_state_dict(selected["model"])
        torch.save(selected, out / "selected.pt")
        (out / "selected.json").write_text(json.dumps(choice, indent=2), encoding="utf-8")
        print(f"[nav/selected] {choice}", flush=True)
    if getattr(env, "perturb", None) is not None:
        env.perturb.measurement_gain = 1.
    if adaptive:
        # Independent fixed-profile evaluation uses a separate seed and a smaller batch.
        print("[nav/ppo] adaptive course complete; evaluate with a fixed push profile", flush=True)
        return records
    return episodes(env, out, model=model.eval(), video=args.nav_video)
