r"""Interactive 3D MuJoCo Motion Dataset Player for CHE (Unitree G1 & AgiBot Lingxi X2).

Plays back the 50Hz multi-posture `.npz` reference motion library (`data/motions/g1` or `data/motions/x2_ultra`)
inside MuJoCo's interactive 3D viewer with live camera tracking, pelvis/head height readout, and optional
obstacle-clearance reference scenes (`empty`, `low_overhang`, `narrow_gap`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

CHE_ROOT = Path(__file__).resolve().parents[2]
for _pkg in ("che_lab",):
    _p = str(CHE_ROOT / "source" / _pkg)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from che_lab.core.embodiment import POSTURE_NAMES, get_embodiment_spec  # noqa: E402
from che_lab.core.mjcf_builder import build_arena_mjcf, get_mujoco_joint_bindings  # noqa: E402


def resolve_motion_files(robot_name: str, clip: str) -> list[Path]:
    folder = "g1" if robot_name == "g1" else "x2_ultra"
    motion_dir = CHE_ROOT / "data" / "motions" / folder
    if not motion_dir.is_dir():
        raise FileNotFoundError(f"Motion dataset directory not found: {motion_dir}")

    if clip == "all":
        files = sorted(motion_dir.glob("*.npz"))
    else:
        cand = Path(clip)
        if not cand.is_file():
            cand = motion_dir / (clip if clip.endswith(".npz") else f"{clip}.npz")
        if not cand.is_file():
            available = [p.stem for p in sorted(motion_dir.glob("*.npz"))]
            raise FileNotFoundError(f"Clip '{clip}' not found in {motion_dir}. Available: {available}")
        files = [cand]

    if not files:
        raise FileNotFoundError(f"No .npz clips found in {motion_dir}")
    return files


def play_dataset(
    robot_name: str = "g1",
    clip: str = "all",
    scenario: str = "empty",
    speed: float = 1.0,
    loops: int = 0,
    headless_steps: int = 0,
) -> dict[str, float]:
    """Play `.npz` motion dataset in MuJoCo 3D viewer (or run `headless_steps` for non-interactive check)."""
    spec = get_embodiment_spec(robot_name, dof_mode=29)
    files = resolve_motion_files(spec.robot_name, clip)
    model, data, _ = build_arena_mjcf(spec.robot_name, scenario=scenario)

    qpos_adrs, _, _ = get_mujoco_joint_bindings(model, spec.canonical_joint_names)
    extra_qpos_adrs: list[int] = []
    for extra_jn in spec.extra_locked_joints:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, extra_jn)
        if jid >= 0:
            extra_qpos_adrs.append(int(model.jnt_qposadr[jid]))

    torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.anchor_body_name)
    head_top_above_torso = 0.495 if spec.robot_name == "g1" else 0.485

    clips: list[tuple[str, dict[str, np.ndarray]]] = []
    for f in files:
        d = dict(np.load(f, allow_pickle=False))
        clips.append((f.stem, d))

    print(f"[CHE Dataset Player] robot={spec.robot_name} | scenario={scenario} | clips={len(clips)}")
    for name, d in clips:
        pid = int(np.asarray(d.get("posture_id", [0])).reshape(-1)[0])
        rz = d["root_pos_w"][:, 2]
        print(
            f"  - {name:<20s} | posture={POSTURE_NAMES.get(pid, str(pid)):<8s} | "
            f"frames={len(rz):3d} | pelvis_z=[{rz.min():.3f}, {rz.max():.3f}] m"
        )

    def _apply_frame(d: dict[str, np.ndarray], idx: int) -> tuple[float, float]:
        data.qpos[0:3] = d["root_pos_w"][idx]
        data.qpos[3:7] = d["root_quat_w"][idx]
        data.qpos[qpos_adrs] = d["joint_pos"][idx]
        for eq in extra_qpos_adrs:
            data.qpos[eq] = 0.0
        mujoco.mj_forward(model, data)
        torso_rot = data.xmat[torso_bid].reshape(3, 3)
        head_apex = data.xpos[torso_bid] + torso_rot @ np.array([0.02, 0.0, head_top_above_torso])
        return float(data.qpos[2]), float(head_apex[2])

    if headless_steps > 0:
        min_head = 10.0
        min_pelvis = 10.0
        steps_done = 0
        for name, d in clips:
            n_f = d["joint_pos"].shape[0]
            for i in range(min(n_f, headless_steps)):
                pz, hz = _apply_frame(d, i)
                min_pelvis = min(min_pelvis, pz)
                min_head = min(min_head, hz)
                steps_done += 1
        return {"clips": float(len(clips)), "steps": float(steps_done), "min_pelvis_z": min_pelvis, "min_head_z": min_head}

    print("[CHE Dataset Player] Opening MuJoCo 3D viewer (close the window or press Ctrl+C to exit)...")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 2.6
        viewer.cam.elevation = -14.0
        viewer.cam.azimuth = 135.0
        loop_idx = 0
        while viewer.is_running():
            for name, d in clips:
                if not viewer.is_running():
                    break
                fps = float(np.asarray(d.get("fps", [50])).reshape(-1)[0])
                dt = 1.0 / max(1.0, fps * max(0.1, speed))
                pid = int(np.asarray(d.get("posture_id", [0])).reshape(-1)[0])
                n_f = d["joint_pos"].shape[0]
                print(f"[Playing] {name} (posture={POSTURE_NAMES.get(pid, str(pid))}, frames={n_f}) ...", flush=True)
                for i in range(n_f):
                    if not viewer.is_running():
                        break
                    t0 = time.perf_counter()
                    pz, hz = _apply_frame(d, i)
                    viewer.cam.lookat[0] = float(data.qpos[0])
                    viewer.cam.lookat[1] = float(data.qpos[1])
                    viewer.cam.lookat[2] = max(0.45, pz)
                    viewer.sync()
                    if i == n_f // 2:
                        print(f"    mid-frame pelvis_z={pz:.3f}m, head_apex_z={hz:.3f}m", flush=True)
                    rem = dt - (time.perf_counter() - t0)
                    if rem > 0.0:
                        time.sleep(rem)
            loop_idx += 1
            if loops > 0 and loop_idx >= loops:
                break
    return {"clips": float(len(clips)), "loops": float(loop_idx)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Play CHE multi-posture `.npz` motion dataset in MuJoCo 3D viewer.")
    parser.add_argument("--robot", type=str, default="g1", choices=["g1", "x2"], help="Robot embodiment.")
    parser.add_argument(
        "--clip",
        type=str,
        default="all",
        help="Clip stem (e.g. crouch_walk_deep, crouch_transition, sidestep_left, upright_walk_00) or 'all'.",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="empty",
        choices=["empty", "low_overhang", "narrow_gap", "mixed_corridor"],
        help="Background MuJoCo scene for visual height/width clearance reference.",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier.")
    parser.add_argument("--loops", type=int, default=0, help="Number of full cycles (0 = loop until window closed).")
    parser.add_argument("--headless_steps", type=int, default=0, help="Run N frames headless per clip for quick check.")
    args = parser.parse_args()

    play_dataset(
        robot_name=args.robot,
        clip=args.clip,
        scenario=args.scenario,
        speed=args.speed,
        loops=args.loops,
        headless_steps=args.headless_steps,
    )


if __name__ == "__main__":
    main()
