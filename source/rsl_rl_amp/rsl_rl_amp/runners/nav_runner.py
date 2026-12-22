"""IsaacLab first-course driver for the X2 head-depth navigation task."""
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path

import torch

from che_lab.core.nav_teacher import TEACHER_SHA, load_teacher
from che_lab.core.x2_door import DOOR_WIDTH
from che_lab.core.x2_corridor import MIXED_WIDTH, milestones, route_name
from che_lab.core.x2_transfer import PROFILES
from che_lab.core.x2_amp import X2MotionDataset
from che_lab.core.x2_nav import CAMERA, DT, TASK, VISION_PERIOD, applied_action
from rsl_rl_amp.algorithms.nav_learning import NavPPO, imitate
from rsl_rl_amp.modules.nav_gtrxl import BeamStudent, CorridorStudent, CourseStudent, DoorStudent, RobustStudent, navigation_model
from rsl_rl_amp.storage.nav_sequence import Recorder


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def episodes(env, output, *, teacher=None, model=None, video=False):
    """One first episode per stream. Ignore auto-reset tails in both metrics and training."""
    teaching = teacher is not None
    name = "teacher" if teaching else "student"
    obs, _ = env.reset()
    n = env.num_envs
    track = env.cfg.viewer.env_index if video else 0
    memory = None if teaching else model.initial(n)
    recorder = Recorder(env.cfg.depth_delay)
    labels, metrics, commands = [], [], []
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    start = env.common_step_counter
    frames = []
    layouts = env.layout.cpu().tolist() if hasattr(env, "layout") else None
    decisions = []
    beam_samples = []
    door_samples = []
    corridor_samples = []
    for t in range(env.max_episode_length):
        tick = env.common_step_counter
        image = recorder.record(obs, tick)
        if teaching:
            teacher_obs = env.teacher_observation()
            commands.append(teacher_obs[:, 7:11].clone())
            action = teacher(teacher_obs)
        else:
            action, _, memory = model(obs["policy"], image, obs["stamp"], memory)
            decisions.append(memory.landmark[:, 0].clone())
        action = applied_action(action, env.active_action_scale)
        if video and t % VISION_PERIOD == 0 and alive[track]:
            frames.append(env.render().copy())
        labels.append(action)
        obs, _, term, timeout, info = env.step(action)
        done = term | timeout
        recorder.finish_step(done)
        m = info["nav"]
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
        if layouts is not None:
            gx, gy, yaw, px, py = layouts[i][:5]
            kind = int(sides[length-1, i]) if sides is not None else 0
            rows[-1].update(goal_x=gx, goal_y=gy, start_yaw=yaw)
            if corridor_data is not None:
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
                    rows[-1].update(milestones(path[:, 4].int().tolist(), sides[:length, i].tolist()))
                if i == track:
                    write_csv(output / f"{name}_corridor.csv", [
                        dict(tick=j, x=float(p[0]), y=float(p[1]), height=float(p[2]), yaw=float(p[3]),
                             stage=int(p[4]), landmark=int(sides[j, i]), distance=float(episode[j, 3]),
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
                             entered=bool(p[3]), cleared=bool(p[4]), landmark=int(sides[j, i]),
                             distance=float(episode[j, 3]), speed=float(episode[j, 4]), held=int(episode[j, 8]))
                        for j, p in enumerate(profile)])
            elif beam_data is not None:
                profile = beam_data[:length, i]
                overlap = torch.isfinite(episode[:, 10])
                rows[-1].update(beam_x=px, beam_bottom=py, landmark=kind,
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
    if not teaching:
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
    if teaching:
        accepted = torch.tensor([r["accepted"] for r in rows], device=env.device)
        # Invalid and auto-reset steps remain diagnostic only. An accepted prefix
        # has exactly one episode ID (stream index, episode 0) and a contiguous clock.
        usable = lengths * accepted
        torch.save(dict(start_tick=start, dt=DT, states=seq.state, stamps=seq.stamp,
                        episode_ids=torch.arange(n, device=env.device),
                        images=seq.frames, actions=actions, commands=torch.stack(commands),
                        done=seq.done, first_lengths=lengths,
                        accepted_lengths=usable, metrics=data, teacher_sha=TEACHER_SHA),
                   output / "rollout.pt")
        if not accepted.any():
            raise RuntimeError("No acceptable demonstrations. Inspect teacher_episodes.csv and rollout.pt.")
        return seq, actions, usable, torch.stack(commands)


def run_navigation(env, cfg, args, directory):
    out = Path(directory)
    if torch.device(env.device) != torch.device(cfg.device):
        raise ValueError("Use identical simulation and learning devices for X2 navigation")
    if cfg.max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    stage = args.nav_stage
    spec = env.robot_spec
    meta = dict(task=TASK, stage=stage, seed=cfg.seed, teacher_sha=TEACHER_SHA,
                course=env.cfg.course, blind=env.cfg.blind, head_pitch=env.cfg.head_pitch,
                camera=asdict(CAMERA), padded_intrinsics=CAMERA.letterbox()[2],
                joints=spec.active_joint_names, action_scale=spec.active_action_scale.tolist(),
                default_position=spec.default_active_pos.tolist(), control_dt=DT, depth_period=VISION_PERIOD,
                depth_delay=env.cfg.depth_delay, brake_at=env.cfg.brake_at,
                normalization="fixed: omega*0.25, qd*0.05, depth_m/6, goal_m")
    saved = None
    if args.resume_ckpt:
        saved = torch.load(args.resume_ckpt, map_location=env.device, weights_only=True)
        if saved["meta"]["task"] != TASK:
            raise ValueError("Expected a navigation student checkpoint")
        if saved["meta"].get("inference_only") and stage != "eval":
            raise ValueError("Use the original training checkpoint for resume")
        if args.nav_early_return:
            if "right_margin" not in saved["model"]:
                raise ValueError("Expected the wide-margin CourseStudent")
            saved["model"]["return_window"] = torch.tensor([.67, .72], device=env.device)
    model = navigation_model(saved).to(env.device)
    if saved:
        model.load_state_dict(saved["model"])
    if stage in ("ppo", "eval") and saved is None:
        raise ValueError("Use --resume_ckpt with a distilled navigation checkpoint")
    beam = env.cfg.course == "beam"
    door = env.cfg.course == "door"
    mixed = env.cfg.course == "mixed"
    corridor = env.cfg.course in ("corridor", "mixed")
    target = RobustStudent if mixed else CorridorStudent if corridor else DoorStudent if door else BeamStudent if beam else CourseStudent
    upgrade = env.cfg.course != "straight" and not isinstance(model, target)
    if door or corridor:
        meta.update(door_width=MIXED_WIDTH if mixed else DOOR_WIDTH, door_thickness=env.cfg.door_thickness)
    if env.perturb:
        meta.update(sim2real=env.cfg.sim2real, noise=PROFILES[env.cfg.sim2real],
                    calibration=env.perturb.params.cpu().tolist())
    if env.cfg.course == "corridor" and upgrade and stage == "eval":
        model = CorridorStudent.transfer(model)
    if stage != "eval":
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
        from hashlib import sha256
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
    bank = X2MotionDataset(cfg.amp_data, env, device=env.device)
    if bank.observation_dim != 261 or len(bank.motion_files) != 38:
        raise ValueError("V4 / AMP layout mismatch")
    if stage == "bc":
        sequence, labels, lengths, commands = episodes(env, out, teacher=teacher, video=args.nav_video)
        if saved is None:
            model.fit_course(teacher, sequence.state, commands, lengths)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.algorithm.learning_rate)
    else:
        if saved["meta"]["stage"] == "bc" or upgrade:
            # Set exploration only at the BC -> PPO transition, never on resume.
            with torch.no_grad():
                model.log_std.fill_(math.log(cfg.policy.init_noise_std))
        rl = NavPPO(env, model, bank, snapshot, cfg)
        optimizer = rl.opt

    offset = 0
    if saved and saved["meta"]["stage"] == stage and not upgrade:
        optimizer.load_state_dict(saved["optimizer"])
        offset = saved["iteration"]
        if stage == "ppo":
            rl.disc.load_state_dict(saved["disc"])
            rl.disc_opt.load_state_dict(saved["disc_optimizer"])
    model.train()
    records = []
    for i in range(1, cfg.max_iterations + 1):
        if stage == "bc":
            loss = imitate(model, optimizer, sequence, labels, lengths, env.active_action_scale, cfg.num_steps_per_env)
            stats = dict(mse=loss)
        else:
            stats = rl.iteration()
        iteration = offset + i
        records.append(dict(iteration=iteration, **stats))
        print(f"[nav/{stage}] {records[-1]}", flush=True)
        if i == cfg.max_iterations or iteration % cfg.save_interval == 0:
            write_csv(out / "training.csv", records)
            state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), iteration=iteration, meta=meta)
            if stage == "ppo":
                state.update(disc=rl.disc.state_dict(), disc_optimizer=rl.disc_opt.state_dict())
            torch.save(state, out / f"{stage}_{iteration}.pt")
    episodes(env, out, model=model.eval(), video=args.nav_video)
