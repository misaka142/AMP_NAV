"""Offline numerical initialization from accepted X2 MuJoCo episodes. No simulator required."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
for package in ("che_lab", "rsl_rl_amp"):
    sys.path.insert(0, str(ROOT / "source" / package))

from che_lab.core.embodiment import get_embodiment_spec
from che_lab.core.x2_nav import CAMERA, STATE_DIM, TASK
from che_lab.core.nav_teacher import load_teacher
from rsl_rl_amp.algorithms.nav_calibration import calibrate_balance, fit_reference
from rsl_rl_amp.modules.nav_gtrxl import RobustStudent, navigation_model


def sample(folder):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if (summary["status"] != "success" or summary["held_s"] < 3. or summary.get("blind") or
            summary.get("mask_depth") or summary.get("end_to_end")):
        raise ValueError(f"Expected a successful unmasked expert episode at {folder}")
    path = folder / "student_trace.pt"
    trace = torch.load(path, map_location="cpu", weights_only=True)
    delivered = (trace["stamps"] >= 0).nonzero()
    if not len(delivered):
        raise ValueError(f"Missing valid depth at {folder}")
    t = int(delivered[0])
    state, image = trace["states"][t], trace["images"][t]
    if tuple(state.shape) != (STATE_DIM+2,) or tuple(image.shape) != (2, 48, 64) or not image[1].any():
        raise ValueError(f"Unexpected sensor packet at {folder}")
    record = dict(sha256=sha256(path.read_bytes()).hexdigest(), seed=summary["seed"], tick=t,
                  goal=[summary["goal_x"], summary["goal_y"]], cleared=bool(summary.get("cleared")))
    return state, image, record


def initialize(checkpoint, episodes, output, seed, *, balance=False, teacher_ckpt=None):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    expert = navigation_model(saved)
    meta = saved["meta"]
    spec = get_embodiment_spec("x2", 29)
    if (not isinstance(expert, RobustStudent) or meta["task"] != TASK or meta["course"] != "mixed"
            or list(meta["joints"]) != list(spec.active_joint_names)):
        raise ValueError("Expected a mixed 29-joint X2 RobustStudent checkpoint")
    torch.testing.assert_close(torch.as_tensor(meta["action_scale"]), torch.as_tensor(spec.active_action_scale))
    expert.load_state_dict(saved["model"])
    states, images, sources = zip(*(sample(path) for path in episodes))
    if {r["cleared"] for r in sources} != {False, True}:
        raise ValueError("Supply both clear approaches and successful overhead passages")
    images = torch.stack(images)
    student = fit_reference(expert.eval(), torch.stack(states), images, seed)
    info = {k: meta[k] for k in ("task", "teacher_sha", "head_pitch", "joints", "action_scale",
                                 "default_position", "control_dt", "depth_period", "normalization")}
    info.update(model_type=type(student).__name__, stage="calibration", end_to_end=True,
                course="turn+beam", state_dim=STATE_DIM+2, camera=asdict(CAMERA),
                padded_intrinsics=CAMERA.letterbox()[2], seed=seed, sources=list(sources),
                expert_sha256=sha256(checkpoint.read_bytes()).hexdigest())
    if balance:
        teacher, _ = load_teacher(teacher_ckpt)
        info["balance"] = calibrate_balance(student, teacher, images, seed)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(dict(meta=info, iteration=0, model=student.state_dict()), output / "student.pt")
    (output / "initialization.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Initialized {output / 'student.pt'} from {len(episodes)} accepted camera frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--balance", action="store_true", help="Calibrate stability and depth noise response")
    parser.add_argument("--teacher_ckpt", type=Path, help="Pinned Posture-v2 snapshot for --balance only")
    args = parser.parse_args()
    if args.teacher_ckpt and not args.balance:
        parser.error("--teacher_ckpt requires --balance")
    initialize(args.expert, args.episodes, args.output, args.seed, balance=args.balance,
               teacher_ckpt=args.teacher_ckpt)
