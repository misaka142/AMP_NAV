"""Read-only Posture-v2 snapshot used to label the first navigation course."""
from hashlib import sha256
from pathlib import Path

import torch
from rsl_rl_amp.modules.nav_gtrxl import mlp

from .embodiment import CHE_ROOT

TEACHER_SHA = "ca187aa7ced19f7354679383c9ce1acbd25e5b7a41730254a7337f292aee7cc1"


def load_amp_snapshot(path=None):
    if path is None:
        paths = [CHE_ROOT / "outputs/x2_posture_v2_2500/model_2500.pt",
                 CHE_ROOT / "outputs/logs/che_x2_posture_v2_29dof/2026-12-21_12-11-47/model_2500.pt"]
        path = next((p for p in paths if p.is_file()), paths[0])
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != TEACHER_SHA:
        raise ValueError("Expected the archived Posture-v2 2500 checkpoint")
    # The pinned file includes a pickled AMP Normalizer.
    from io import BytesIO
    ckpt = torch.load(BytesIO(data), map_location="cpu", weights_only=False)
    if ckpt["iter"] != 2500 or ckpt["discriminator_state_dict"]["trunk.0.weight"].shape[1] != 522:
        raise ValueError("Unexpected teacher iteration or discriminator layout")
    return ckpt


def load_teacher(path=None, device="cpu"):
    ckpt = load_amp_snapshot(path)
    actor = mlp(104, 29)
    actor.load_state_dict({k[6:]: v for k, v in ckpt["model_state_dict"].items() if k.startswith("actor.")})
    if not all(torch.isfinite(p).all() for p in actor.parameters()):
        raise ValueError("Non-finite Posture-v2 parameters")
    return actor.to(device).eval().requires_grad_(False), ckpt
