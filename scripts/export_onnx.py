"""Unified Policy Exporter (TorchScript JIT + Pure NumPy Weights + Standard ONNX + Deploy Metadata).

Works completely offline (no Isaac Sim / IsaacLab required) on both `rsl_rl_amp` checkpoints (`model_*.pt`)
and `SuperMimicTrackerPolicy` checkpoints (`checkpoint_type == "supermimic_tracker"`).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn

CHE_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("rsl_rl_amp", "che_lab"):
    _p = str(CHE_ROOT / "source" / _pkg)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from che_lab.core.embodiment import CANONICAL_29DOF_JOINTS, get_embodiment_spec  # noqa: E402
from che_lab.core.obs_builder import TaskObsMode, get_policy_obs_dim  # noqa: E402
from che_lab.supermimic.wm_and_networks import SuperMimicTrackerPolicy  # noqa: E402
from rsl_rl_amp.modules.actor_critic import ActorCritic  # noqa: E402


class DeterministicActorDeployModule(nn.Module):
    """Clean single-input (`obs`) -> single-output (`actions`) wrapper for ONNX & TorchScript deployment."""

    def __init__(self, actor: nn.Module) -> None:
        super().__init__()
        self.actor = copy.deepcopy(actor).cpu().eval()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)


def _is_supermimic_tracker_checkpoint(raw: object) -> bool:
    if not isinstance(raw, dict):
        return False
    if raw.get("checkpoint_type") == "supermimic_tracker":
        return True
    sd = raw.get("policy_state_dict")
    return isinstance(sd, dict) and any(k.startswith("obs_rms.") or k == "residual_mask" for k in sd)


def _export_supermimic_tracker_bundle(
    raw: dict,
    out_dir: Path,
    robot_name: str,
    dof_mode: int,
) -> dict[str, Path]:
    rob = str(raw.get("robot_name", robot_name))
    dof = int(raw.get("dof_mode", dof_mode))
    spec = get_embodiment_spec(rob, dof_mode=dof)
    expected_obs = get_policy_obs_dim(spec, "universal_tracker")

    hidden_dims = tuple(int(h) for h in raw.get("hidden_dims", (512, 256, 128)))
    use_ref_residual = bool(raw.get("use_ref_residual", True))
    legs_use_residual = bool(raw.get("legs_use_residual", False))

    policy = SuperMimicTrackerPolicy(
        spec=spec,
        hidden_dims=hidden_dims,
        use_ref_residual=use_ref_residual,
        legs_use_residual=legs_use_residual,
    )
    policy.load_state_dict(raw["policy_state_dict"], strict=True)
    policy.cpu().eval()
    for p in policy.parameters():
        p.requires_grad_(False)

    if policy.obs_dim != expected_obs or policy.action_dim != spec.num_actions:
        raise ValueError(
            f"SuperMimic checkpoint shape ({policy.obs_dim} -> {policy.action_dim}) mismatches "
            f"{rob} {dof}-DoF universal_tracker ({expected_obs} -> {spec.num_actions})."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}

    # 1. TorchScript JIT export
    jit_path = out_dir / "policy_jit.pt"
    scripted = torch.jit.script(policy)
    scripted.save(str(jit_path))
    artifacts["jit"] = jit_path

    # 2. Pure NumPy MLP export when no residual shortcut is enabled (obs_rms folded into layer 0)
    if not policy.use_ref_residual:
        np_dict: dict[str, np.ndarray] = {}
        mean_np = policy.obs_rms.mean.detach().cpu().numpy().astype(np.float32)
        std_np = np.sqrt(policy.obs_rms.var.detach().cpu().numpy().astype(np.float32) + policy.obs_rms.eps)
        layer_idx = 0
        for mod in policy.mlp:
            if isinstance(mod, nn.Linear):
                w = mod.weight.detach().cpu().numpy().astype(np.float32)
                b = mod.bias.detach().cpu().numpy().astype(np.float32)
                if layer_idx == 0:
                    w = w / std_np[None, :]
                    b = b - (w @ mean_np)
                np_dict[f"w_{layer_idx}"] = w
                np_dict[f"b_{layer_idx}"] = b
                layer_idx += 1
        np_dict["num_layers"] = np.array([layer_idx], dtype=np.int64)
        npz_path = out_dir / "policy_mlp_numpy.npz"
        np.savez_compressed(npz_path, **np_dict)
        artifacts["numpy"] = npz_path

    # 3. Standard ONNX export when `onnx` is installed
    onnx_path = out_dir / "policy.onnx"
    try:
        import onnx  # noqa: F401

        dummy = torch.zeros(1, policy.obs_dim, dtype=torch.float32)
        torch.onnx.export(
            policy,
            dummy,
            str(onnx_path),
            export_params=True,
            opset_version=17,
            input_names=["obs"],
            output_names=["actions"],
            dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
        )
        artifacts["onnx"] = onnx_path
    except ImportError:
        pass

    # 4. Deployment metadata JSON
    meta = {
        "policy_type": "supermimic_tracker",
        "robot_name": spec.robot_name,
        "dof_mode": spec.dof_mode,
        "obs_mode": "universal_tracker",
        "obs_dim": policy.obs_dim,
        "action_dim": policy.action_dim,
        "activation": "elu",
        "use_ref_residual": policy.use_ref_residual,
        "legs_use_residual": policy.legs_use_residual,
        "canonical_29dof_joints": list(CANONICAL_29DOF_JOINTS),
        "active_joint_names": list(spec.active_joint_names),
        "extra_locked_joints": list(spec.extra_locked_joints),
        "default_joint_pos_29": spec.default_joint_pos_29.tolist(),
        "stiffness_29": spec.stiffness_29.tolist(),
        "damping_29": spec.damping_29.tolist(),
        "effort_limit_29": spec.effort_limit_29.tolist(),
        "action_scale_29": spec.action_scale_29.tolist(),
    }
    meta_path = out_dir / "deploy_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    artifacts["meta"] = meta_path
    return artifacts


def infer_actor_architecture_from_state_dict(state_dict: dict[str, torch.Tensor]) -> tuple[int, list[int], int]:
    """Infer `(obs_dim, hidden_dims, action_dim)` directly from `actor.*` linear weight tensors."""
    linear_keys = sorted(
        [k for k in state_dict if k.startswith("actor.") and k.endswith(".weight") and state_dict[k].ndim == 2],
        key=lambda x: int(x.split(".")[1]),
    )
    if not linear_keys:
        raise KeyError("No `actor.<idx>.weight` tensors found in checkpoint state_dict.")
    obs_dim = int(state_dict[linear_keys[0]].shape[1])
    hidden_dims = [int(state_dict[k].shape[0]) for k in linear_keys[:-1]]
    act_dim = int(state_dict[linear_keys[-1]].shape[0])
    return obs_dim, hidden_dims, act_dim


def export_checkpoint_bundle(
    ckpt_path: Path,
    out_dir: Path,
    robot_name: str = "g1",
    dof_mode: int = 29,
    obs_mode: TaskObsMode = "perceptive_nav",
) -> dict[str, Path]:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if _is_supermimic_tracker_checkpoint(raw):
        return _export_supermimic_tracker_bundle(raw, out_dir, robot_name=robot_name, dof_mode=dof_mode)

    spec = get_embodiment_spec(robot_name, dof_mode=dof_mode)
    state_dict = raw["model_state_dict"] if "model_state_dict" in raw else raw

    obs_dim, hidden_dims, act_dim = infer_actor_architecture_from_state_dict(state_dict)
    expected_obs = get_policy_obs_dim(spec, obs_mode)
    if obs_dim != expected_obs or act_dim != spec.num_actions:
        raise ValueError(
            f"Checkpoint shape ({obs_dim} -> {act_dim}) mismatches {robot_name} {dof_mode}-DoF {obs_mode} "
            f"({expected_obs} -> {spec.num_actions})."
        )

    critic_w0 = state_dict.get("critic.0.weight")
    critic_obs_dim = int(critic_w0.shape[1]) if critic_w0 is not None else obs_dim
    ac = ActorCritic(
        num_actor_obs=obs_dim,
        num_critic_obs=critic_obs_dim,
        num_actions=act_dim,
        actor_hidden_dims=hidden_dims,
        critic_hidden_dims=hidden_dims,
        activation="elu",
    )
    ac.load_state_dict(state_dict, strict=False)
    deploy_mod = DeterministicActorDeployModule(ac.actor)

    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}

    # 1. TorchScript JIT export
    jit_path = out_dir / "policy_jit.pt"
    scripted = torch.jit.script(deploy_mod)
    scripted.save(str(jit_path))
    artifacts["jit"] = jit_path

    # 2. Pure NumPy MLP weights export (zero-dependency fallback for embedded / Python runtimes)
    np_dict: dict[str, np.ndarray] = {}
    layer_idx = 0
    for mod in deploy_mod.actor:
        if isinstance(mod, nn.Linear):
            np_dict[f"w_{layer_idx}"] = mod.weight.detach().cpu().numpy().astype(np.float32)
            np_dict[f"b_{layer_idx}"] = mod.bias.detach().cpu().numpy().astype(np.float32)
            layer_idx += 1
    np_dict["num_layers"] = np.array([layer_idx], dtype=np.int64)
    npz_path = out_dir / "policy_mlp_numpy.npz"
    np.savez_compressed(npz_path, **np_dict)
    artifacts["numpy"] = npz_path

    # 3. Standard ONNX export (for AgiBot `AimDK_X2` C++ ONNX Runtime / TensorRT) when `onnx` is installed
    onnx_path = out_dir / "policy.onnx"
    try:
        import onnx  # noqa: F401

        dummy = torch.zeros(1, obs_dim, dtype=torch.float32)
        torch.onnx.export(
            deploy_mod,
            dummy,
            str(onnx_path),
            export_params=True,
            opset_version=17,
            input_names=["obs"],
            output_names=["actions"],
            dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
        )
        artifacts["onnx"] = onnx_path
    except ImportError:
        pass

    # 4. Deployment metadata JSON
    meta = {
        "robot_name": spec.robot_name,
        "dof_mode": spec.dof_mode,
        "obs_mode": obs_mode,
        "obs_dim": obs_dim,
        "action_dim": act_dim,
        "activation": "elu",
        "canonical_29dof_joints": list(CANONICAL_29DOF_JOINTS),
        "active_joint_names": list(spec.active_joint_names),
        "extra_locked_joints": list(spec.extra_locked_joints),
        "default_joint_pos_29": spec.default_joint_pos_29.tolist(),
        "stiffness_29": spec.stiffness_29.tolist(),
        "damping_29": spec.damping_29.tolist(),
        "effort_limit_29": spec.effort_limit_29.tolist(),
        "action_scale_29": spec.action_scale_29.tolist(),
    }
    meta_path = out_dir / "deploy_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    artifacts["meta"] = meta_path
    return artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CHE rsl_rl_amp checkpoint to JIT / NumPy / ONNX bundle.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--robot", type=str, default="g1", choices=["g1", "x2"])
    parser.add_argument("--dof_mode", type=int, default=29, choices=[29, 23])
    parser.add_argument(
        "--obs_mode",
        type=str,
        default="perceptive_nav",
        choices=["vel_3d", "posture_5d", "perceptive_nav", "universal_tracker"],
    )
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args()

    res = export_checkpoint_bundle(args.ckpt, args.out_dir, args.robot, args.dof_mode, args.obs_mode)
    for k, v in res.items():
        print(f"  [Exported {k:<6s}] -> {v}")


if __name__ == "__main__":
    main()
