r"""Local Windows MuJoCo 500Hz Sim-to-Sim Closed-Loop Multi-Posture Navigation Evaluator.

Zero IsaacLab dependency: runs natively in `D:\anaconda\envs\DRL_env` on both **Unitree G1** (`--robot g1`)
and **AgiBot Lingxi X2** (`--robot x2`), across all 4 control architectures:
1. `hierarchical_vel`     (Criterion 1): 10Hz Obstacle Planner -> 50Hz AMP Upright Velocity Policy
2. `hierarchical_posture` (Criterion 2A): 10Hz 3D Clearance Planner -> 50Hz 5D Posture-Conditioned AMP Policy
3. `single_perceptive`    (Criterion 2B): 50Hz End-to-End 105-Ray 3D Perceptive Multi-Posture Policy
4. `generator_tracker`    (Phase 3): 10Hz Two-Stage Diffusion Motion Generator -> 50Hz Universal Tracker
5. `kinematic_closed_loop`(Zero-ckpt geometric & kinematic closed-loop testbed verifying 3D ray perception +
   crouch/sidestep/upright obstacle clearance across G1 and Lingxi X2 before downloading server RL weights).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import math
from pathlib import Path
import sys
import time
from typing import Callable

import mujoco
import numpy as np
import torch

CHE_ROOT = Path(__file__).resolve().parents[2]
for _pkg in ("rsl_rl_amp", "che_lab"):
    _p = str(CHE_ROOT / "source" / _pkg)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from che_lab.core.embodiment import (  # noqa: E402
    POSTURE_CROUCH,
    POSTURE_NAMES,
    POSTURE_SIDESTEP,
    POSTURE_UPRIGHT,
    EmbodimentSpec,
    get_embodiment_spec,
)
from che_lab.core.generator_model import SceneConditionedMotionGenerator  # noqa: E402
from che_lab.core.hierarchical_planner import HierarchicalNavigationPlanner  # noqa: E402
from che_lab.core.mjcf_builder import (  # noqa: E402
    build_arena_mjcf,
    get_mujoco_joint_bindings,
)
from che_lab.core.obs_builder import (  # noqa: E402
    TaskObsMode,
    build_obs_perceptive_nav_np,
    build_obs_posture_5d_np,
    build_obs_universal_tracker_np,
    build_obs_vel_3d_np,
    get_policy_obs_dim,
    projected_gravity_from_quat_np,
    quat_rotate_inverse_np,
)
from che_lab.core.perception import quat_wxyz_to_yaw_np, raycast_mujoco  # noqa: E402


def load_policy_callable(
    ckpt_path: Path,
    spec: EmbodimentSpec,
    obs_mode: TaskObsMode,
) -> Callable[[np.ndarray], np.ndarray]:
    """Load an exported `.onnx`, TorchScript `policy_jit.pt`, pure NumPy `.npz`, or raw `rsl_rl_amp` `.pt` policy."""
    suffix = ckpt_path.suffix.lower()
    expected_obs = get_policy_obs_dim(spec, obs_mode)

    if suffix == ".npz":
        data = np.load(ckpt_path, allow_pickle=False)
        n_layers = int(data["num_layers"][0])
        weights = [(data[f"w_{i}"], data[f"b_{i}"]) for i in range(n_layers)]

        def _np_infer(obs: np.ndarray) -> np.ndarray:
            x = obs.astype(np.float32)
            for idx, (w, b) in enumerate(weights):
                x = x @ w.T + b
                if idx < n_layers - 1:
                    x = np.where(x > 0.0, x, np.exp(np.minimum(x, 0.0)) - 1.0)  # ELU(alpha=1.0)
            return np.clip(x, -6.0, 6.0)

        return _np_infer

    if suffix == ".onnx":
        import onnxruntime as ort

        sess = ort.InferenceSession(str(ckpt_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name

        def _onnx_infer(obs: np.ndarray) -> np.ndarray:
            out = sess.run(None, {in_name: obs.astype(np.float32)[None, :]})[0][0]
            return np.clip(out, -6.0, 6.0)

        return _onnx_infer

    # Try TorchScript first, then raw `rsl_rl_amp` state_dict
    try:
        jit_mod = torch.jit.load(str(ckpt_path), map_location="cpu")
        jit_mod.eval()

        def _jit_infer(obs: np.ndarray) -> np.ndarray:
            with torch.inference_mode():
                t_in = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                act = jit_mod(t_in)[0].numpy()
            return np.clip(act, -6.0, 6.0)

        _ = _jit_infer(np.zeros(expected_obs, dtype=np.float32))
        return _jit_infer
    except Exception:
        from scripts.export_onnx import infer_actor_architecture_from_state_dict
        from rsl_rl_amp.modules.actor_critic import ActorCritic

        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw["model_state_dict"] if "model_state_dict" in raw else raw
        o_dim, h_dims, a_dim = infer_actor_architecture_from_state_dict(sd)
        c_dim = int(sd["critic.0.weight"].shape[1]) if "critic.0.weight" in sd else o_dim
        ac = ActorCritic(o_dim, c_dim, a_dim, actor_hidden_dims=h_dims, critic_hidden_dims=h_dims, activation="elu")
        ac.load_state_dict(sd, strict=False)
        ac.eval()

        def _pt_infer(obs: np.ndarray) -> np.ndarray:
            with torch.inference_mode():
                t_in = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                act = ac.act_inference(t_in)[0].numpy()
            return np.clip(act, -6.0, 6.0)

        return _pt_infer


@dataclass
class Sim2SimEvalReport:
    robot_name: str
    dof_mode: int
    scenario_name: str
    arch: str
    steps_50hz: int
    reached_goal: bool
    final_goal_dist: float
    fallen: bool
    obstacle_contact_steps: int
    min_pelvis_z: float
    min_head_z: float
    posture_counts: dict[str, int]


def _count_obstacle_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> int:
    """Count active contacts between robot collision geoms and static obstacle geoms (`obs_*`)."""
    hits = 0
    for i in range(data.ncon):
        con = data.contact[i]
        g1_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or ""
        g2_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or ""
        if g1_name.startswith("obs_") or g2_name.startswith("obs_"):
            hits += 1
    return hits


def run_mujoco_sim2sim_episode(
    robot_name: str = "g1",
    dof_mode: int = 29,
    scenario_name: str = "mixed_corridor",
    arch: str = "hierarchical_posture",
    policy_ckpt: Path | None = None,
    generator_ckpt: Path | None = None,
    max_steps_50hz: int = 750,
    sim_dt: float = 0.002,
    use_viewer: bool = False,
) -> Sim2SimEvalReport:
    """Execute a 500Hz physics + 50Hz policy + 10Hz planner/generator closed-loop episode in MuJoCo."""
    spec = get_embodiment_spec(robot_name, dof_mode=dof_mode)
    model, data, scen = build_arena_mjcf(spec.robot_name, scenario=scenario_name, sim_dt=sim_dt)
    decimation = max(1, int(round(0.02 / sim_dt)))

    qpos_adrs, qvel_adrs, ctrl_idxs = get_mujoco_joint_bindings(model, spec.canonical_joint_names)
    extra_bindings: list[tuple[int, int, int]] = []
    for extra_jn in spec.extra_locked_joints:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, extra_jn)
        if jid >= 0:
            act_id = -1
            for a_i in range(model.nu):
                if int(model.actuator_trnid[a_i, 0]) == jid:
                    act_id = a_i
                    break
            extra_bindings.append((int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid]), act_id))

    torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.anchor_body_name)
    head_top_above_torso = 0.495 if spec.robot_name == "g1" else 0.485

    planner = HierarchicalNavigationPlanner(
        spec,
        enable_multiposture=(arch != "hierarchical_vel"),
    )

    obs_mode_map: dict[str, TaskObsMode] = {
        "hierarchical_vel": "vel_3d",
        "hierarchical_posture": "posture_5d",
        "single_perceptive": "perceptive_nav",
        "generator_tracker": "universal_tracker",
    }

    policy_fn: Callable[[np.ndarray], np.ndarray] | None = None
    if arch != "kinematic_closed_loop":
        if policy_ckpt is None:
            raise ValueError(f"--policy_ckpt is required for dynamic architecture '{arch}'.")
        policy_fn = load_policy_callable(policy_ckpt, spec, obs_mode_map[arch])

    generator: SceneConditionedMotionGenerator | None = None
    if arch == "generator_tracker":
        generator = SceneConditionedMotionGenerator(spec, device="cpu")
        if generator_ckpt is not None and generator_ckpt.is_file():
            generator.load(str(generator_ckpt))

    # Preload motion clips for `kinematic_closed_loop` geometric verification
    kin_bank: dict[int, dict[str, np.ndarray]] = {}
    if arch == "kinematic_closed_loop":
        folder = "g1" if spec.robot_name == "g1" else "x2_ultra"
        kin_bank[POSTURE_UPRIGHT] = dict(np.load(CHE_ROOT / "data" / "motions" / folder / "upright_walk_00.npz"))
        kin_bank[POSTURE_CROUCH] = dict(np.load(CHE_ROOT / "data" / "motions" / folder / "crouch_walk_deep.npz"))
        kin_bank[POSTURE_SIDESTEP] = dict(np.load(CHE_ROOT / "data" / "motions" / folder / "sidestep_left.npz"))

    last_action = np.zeros(spec.num_actions, dtype=np.float32)
    cmd = planner.compute_command(
        data.qpos[0:3],
        data.qpos[3:7],
        scen.goal_xy,
        raycast_mujoco(
            model,
            data,
            data.qpos[0:3],
            data.qpos[3:7],
            sensor_height_above_pelvis=float(spec.sensor_offset_torso[2]),
            sensor_forward_offset=float(spec.sensor_offset_torso[0]),
        )[1],
    )

    posture_counts = {name: 0 for name in POSTURE_NAMES.values()}
    obs_contact_steps = 0
    min_pelvis_z = float(data.qpos[2])
    min_head_z = 10.0
    fallen = False
    reached = False

    viewer_ctx = mujoco.viewer.launch_passive(model, data) if use_viewer else None
    try:
        for step in range(max_steps_50hz):
            pelvis_pos = data.qpos[0:3].copy()
            pelvis_quat = data.qpos[3:7].copy()
            rays_norm, rays_raw = raycast_mujoco(
                model,
                data,
                pelvis_pos,
                pelvis_quat,
                sensor_height_above_pelvis=float(spec.sensor_offset_torso[2]),
                sensor_forward_offset=float(spec.sensor_offset_torso[0]),
            )

            if step % 5 == 0:
                cmd = planner.compute_command(pelvis_pos, pelvis_quat, scen.goal_xy, rays_raw)
                if cmd.reached_goal:
                    reached = True
                    break

            posture_counts[POSTURE_NAMES[cmd.posture_id]] += 1

            if arch == "kinematic_closed_loop":
                # Closed-loop integration of 10Hz 3D perception planner + multi-posture motion clips in MuJoCo!
                clip = kin_bank[cmd.posture_id]
                f_idx = step % clip["joint_pos"].shape[0]
                yaw = quat_wxyz_to_yaw_np(pelvis_quat) + cmd.wz * 0.02
                cy, sy = math.cos(yaw), math.sin(yaw)
                data.qpos[0] += (cy * cmd.vx - sy * cmd.vy) * 0.02
                data.qpos[1] += (sy * cmd.vx + cy * cmd.vy) * 0.02
                data.qpos[2] = float(clip["root_pos_w"][f_idx, 2])
                # Combine yaw heading with posture forward pitch tilt from clip
                q_yaw = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float32)
                c_quat = clip["root_quat_w"][f_idx]
                # Extract pure pitch component from clip quaternion
                pitch = 2.0 * math.asin(float(np.clip(c_quat[2], -1.0, 1.0))) if cmd.posture_id == POSTURE_CROUCH else 0.0
                q_pitch = np.array([math.cos(0.5 * pitch), 0.0, math.sin(0.5 * pitch), 0.0], dtype=np.float32)
                w1, x1, y1, z1 = q_yaw
                w2, x2, y2, z2 = q_pitch
                data.qpos[3:7] = [
                    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                ]
                data.qpos[qpos_adrs] = clip["joint_pos"][f_idx]
                mujoco.mj_forward(model, data)
            else:
                # Full 500Hz torque-driven dynamic closed-loop simulation
                ang_vel_b = quat_rotate_inverse_np(pelvis_quat.astype(np.float32), data.qvel[3:6].astype(np.float32))
                # Note: MuJoCo freejoint `qvel[3:6]` is already expressed in body local frame!
                ang_vel_b = data.qvel[3:6].astype(np.float32)
                proj_g = projected_gravity_from_quat_np(pelvis_quat.astype(np.float32))
                q_29 = data.qpos[qpos_adrs].astype(np.float32)
                qd_29 = data.qvel[qvel_adrs].astype(np.float32)
                q_act = q_29[spec.active_indices_in_29]
                qd_act = qd_29[spec.active_indices_in_29]

                if arch == "hierarchical_vel":
                    obs = build_obs_vel_3d_np(spec, ang_vel_b, proj_g, cmd.as_array_3d(), q_act, qd_act, last_action)
                elif arch == "hierarchical_posture":
                    obs = build_obs_posture_5d_np(
                        spec, ang_vel_b, proj_g, float(pelvis_pos[2]), cmd.as_array_5d(), q_act, qd_act, last_action
                    )
                elif arch == "single_perceptive":
                    obs = build_obs_perceptive_nav_np(
                        spec, pelvis_pos, pelvis_quat, ang_vel_b, scen.goal_xy, q_act, qd_act, last_action, rays_norm
                    )
                elif arch == "generator_tracker":
                    assert generator is not None
                    dx = float(scen.goal_xy[0]) - float(pelvis_pos[0])
                    dy = float(scen.goal_xy[1]) - float(pelvis_pos[1])
                    dist = math.hypot(dx, dy)
                    herr = math.atan2(dy, dx) - quat_wxyz_to_yaw_np(pelvis_quat)
                    g_pol = np.array([min(dist, 6.0) / 6.0, math.cos(herr), math.sin(herr)], dtype=np.float32)
                    ref_r4, ref_q = generator.step_50hz_tracker_reference(float(pelvis_pos[2]), q_act, g_pol, rays_norm)
                    obs = build_obs_universal_tracker_np(spec, ang_vel_b, proj_g, ref_r4, ref_q, q_act, qd_act, last_action)
                else:
                    raise ValueError(f"Unsupported arch '{arch}'")

                assert policy_fn is not None
                raw_action = policy_fn(obs)
                last_action = raw_action.copy()
                q_target_29 = spec.expand_action_to_29dof_target(raw_action)

                # Step 500Hz explicit PD motor torques (`decimation` substeps)
                for _ in range(decimation):
                    cur_q = data.qpos[qpos_adrs]
                    cur_qd = data.qvel[qvel_adrs]
                    tau = spec.stiffness_29 * (q_target_29 - cur_q) - spec.damping_29 * cur_qd
                    tau = np.clip(tau, -spec.effort_limit_29, spec.effort_limit_29)
                    data.ctrl[ctrl_idxs] = tau
                    for eq_adr, eqd_adr, e_ctrl in extra_bindings:
                        if e_ctrl >= 0:
                            e_tau = np.clip(-25.0 * data.qpos[eq_adr] - 2.0 * data.qvel[eqd_adr], -2.6, 2.6)
                            data.ctrl[e_ctrl] = e_tau
                    mujoco.mj_step(model, data)

            # Metrics & safety monitoring
            if _count_obstacle_contacts(model, data) > 0:
                obs_contact_steps += 1
            cur_pz = float(data.qpos[2])
            min_pelvis_z = min(min_pelvis_z, cur_pz)
            torso_rot = data.xmat[torso_bid].reshape(3, 3)
            head_apex = data.xpos[torso_bid] + torso_rot @ np.array([0.02, 0.0, head_top_above_torso])
            min_head_z = min(min_head_z, float(head_apex[2]))

            proj_gz = float(projected_gravity_from_quat_np(data.qpos[3:7].astype(np.float32))[2])
            min_allow_z = 0.32 if spec.robot_name == "g1" else 0.26
            if cur_pz < min_allow_z or proj_gz > -0.30:
                fallen = True
                break

            rem_dist = math.hypot(float(scen.goal_xy[0]) - float(data.qpos[0]), float(scen.goal_xy[1]) - float(data.qpos[1]))
            if rem_dist <= planner.goal_tolerance:
                reached = True
                break

            if viewer_ctx is not None:
                viewer_ctx.sync()
                time.sleep(0.02)
    finally:
        if viewer_ctx is not None:
            viewer_ctx.close()

    final_dist = math.hypot(float(scen.goal_xy[0]) - float(data.qpos[0]), float(scen.goal_xy[1]) - float(data.qpos[1]))
    return Sim2SimEvalReport(
        robot_name=spec.robot_name,
        dof_mode=spec.dof_mode,
        scenario_name=scenario_name,
        arch=arch,
        steps_50hz=step + 1,
        reached_goal=reached,
        final_goal_dist=final_dist,
        fallen=fallen,
        obstacle_contact_steps=obs_contact_steps,
        min_pelvis_z=min_pelvis_z,
        min_head_z=min_head_z,
        posture_counts=posture_counts,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CHE MuJoCo 500Hz Sim-to-Sim Multi-Posture Navigation Verification.")
    parser.add_argument("--robot", type=str, default="g1", choices=["g1", "x2"])
    parser.add_argument("--dof_mode", type=int, default=29, choices=[29, 23])
    parser.add_argument(
        "--scenario",
        type=str,
        default="mixed_corridor",
        choices=["empty", "pillars_flat", "low_overhang", "narrow_gap", "mixed_corridor"],
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="kinematic_closed_loop",
        choices=["hierarchical_vel", "hierarchical_posture", "single_perceptive", "generator_tracker", "kinematic_closed_loop"],
    )
    parser.add_argument("--policy_ckpt", type=Path, default=None)
    parser.add_argument("--generator_ckpt", type=Path, default=None)
    parser.add_argument("--max_steps", type=int, default=800)
    parser.add_argument("--viewer", action="store_true", help="Launch interactive 3D MuJoCo viewer window.")
    args = parser.parse_args()

    rep = run_mujoco_sim2sim_episode(
        robot_name=args.robot,
        dof_mode=args.dof_mode,
        scenario_name=args.scenario,
        arch=args.arch,
        policy_ckpt=args.policy_ckpt,
        generator_ckpt=args.generator_ckpt,
        max_steps_50hz=args.max_steps,
        use_viewer=args.viewer,
    )
    print(
        f"[CHE Sim2Sim] robot={rep.robot_name} ({rep.dof_mode}-DoF) | scenario={rep.scenario_name} | arch={rep.arch}\n"
        f"  reached_goal={rep.reached_goal} | final_dist={rep.final_goal_dist:.3f}m | fallen={rep.fallen} | "
        f"obstacle_contacts={rep.obstacle_contact_steps}\n"
        f"  min_pelvis_z={rep.min_pelvis_z:.3f}m | min_head_z={rep.min_head_z:.3f}m | postures={rep.posture_counts}"
    )


if __name__ == "__main__":
    main()
