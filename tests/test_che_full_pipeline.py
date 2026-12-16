"""End-to-End Verification Suite for CHE Multi-Posture Humanoid Obstacle-Avoidance Navigation.

Covers 12 comprehensive hardware-aligned & physics-verified tests across Unitree G1 and AgiBot Lingxi X2:
- Test 1: G1 & Lingxi X2 29-DoF / 23-DoF embodiment specs & exact `-pi/2` elbow kinematic retargeting
- Test 2: GPU PyTorch `raycast_boxes_torch` vs MuJoCo C `mj_multiRay` isomorphism (`max_err < 1e-4 m`)
- Test 3: 3D multi-layer ray clearance decoding for suspended overhangs (`0.98m`) & narrow doorways (`0.40m`)
- Test 4: PyTorch vs NumPy observation isomorphism (`< 1e-6`) across all 4 task modes (`vel_3d`, `posture_5d`, `perceptive_nav`, `universal_tracker`)
- Test 5: Enhanced `beyondAMP` `MotionDataset` joint/body auto-permutation & 3-posture balanced sampling
- Test 6: `rsl_rl_amp` `AMPPPO` + `AMPDiscriminator` rollout, gradient penalty, and parameter update step
- Test 7: 10Hz Two-Stage Diffusion `SceneConditionedMotionGenerator` context-aware crouch vs upright synthesis & latency
- Test 8: `export_onnx.py` JIT + NumPy MLP + metadata export round-trip equivalence (`< 1e-5`)
- Test 9: Unitree G1 500Hz MuJoCo dynamic PD standing stability & all 4 policy architectures closed-loop execution
- Test 10: Unitree G1 `mixed_corridor` (low overhang -> narrow doorway -> pillar -> goal) zero-collision traversal
- Test 11: AgiBot Lingxi X2 500Hz dynamic PD standing stability & `mixed_corridor` zero-collision cross-embodiment traversal
- Test 12: Lingxi X2 real-robot deployment safety supervisor (`BOOT_RAMP` -> `ACTIVE_POLICY` -> `DAMPING_ESTOP`) & source purity audit
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import time

import mujoco
import numpy as np
import torch

CHE_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("beyondAMP", "rsl_rl_amp", "che_lab"):
    _p = str(CHE_ROOT / "source" / _pkg)
    if _p not in sys.path:
        sys.path.insert(0, _p)
if str(CHE_ROOT) not in sys.path:
    sys.path.insert(0, str(CHE_ROOT))

from beyondAMP.motion.motion_dataset import MotionDataset, MotionDatasetCfg  # noqa: E402
from che_lab.core.embodiment import (  # noqa: E402
    CANONICAL_29DOF_JOINTS,
    POSTURE_CROUCH,
    get_embodiment_spec,
    retarget_g1_to_x2_canonical,
)
from che_lab.core.generator_model import MotionGeneratorCfg, SceneConditionedMotionGenerator  # noqa: E402
from che_lab.core.mjcf_builder import build_arena_mjcf, get_mujoco_joint_bindings  # noqa: E402
from che_lab.core.obs_builder import (  # noqa: E402
    build_obs_perceptive_nav_np,
    build_obs_posture_5d_np,
    build_obs_torch,
    build_obs_universal_tracker_np,
    build_obs_vel_3d_np,
    get_policy_obs_dim,
    projected_gravity_from_quat_np,
)
from che_lab.core.perception import (  # noqa: E402
    analyze_corridor_clearance_np,
    obstacles_to_torch_tensors,
    raycast_boxes_torch,
    raycast_mujoco,
)
from deploy.agibot_x2.x2_deploy_bridge import (  # noqa: E402
    DeployState,
    LingxiX2DeployController,
    X2_SDK_31DOF_MOTOR_NAMES,
)
from rsl_rl_amp.algorithms.amp_ppo.amp_ppo import AMPPPO  # noqa: E402
from rsl_rl_amp.modules.actor_critic import ActorCritic  # noqa: E402
from rsl_rl_amp.modules.amp_discriminator import AMPDiscriminator  # noqa: E402
from rsl_rl_amp.utils.utils import Normalizer  # noqa: E402
from scripts.export_onnx import export_checkpoint_bundle  # noqa: E402
from scripts.sim2sim.run_mujoco_nav import load_policy_callable, run_mujoco_sim2sim_episode  # noqa: E402


def _make_zero_init_checkpoint(path: Path, obs_dim: int, act_dim: int, spec=None, q_rel_offset: int = 9) -> Path:
    """Create a deterministic IMU+ankle-balanced `rsl_rl_amp` checkpoint verifying obs signs & 500Hz PD stability."""
    ac = ActorCritic(
        num_actor_obs=obs_dim,
        num_critic_obs=obs_dim + 9,
        num_actions=act_dim,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[256, 256, 128],
        activation="elu",
    )
    with torch.no_grad():
        linears = [m for m in ac.actor if isinstance(m, torch.nn.Linear)]
        for m in linears:
            m.weight.zero_()
            m.bias.zero_()
        if spec is not None:
            # Wire closed-loop IMU pitch/roll + ankle stiffness feedback through symmetric ELU channels!
            s = 0.04
            la_idx = list(spec.active_joint_names).index("left_ankle_pitch_joint")
            ra_idx = list(spec.active_joint_names).index("right_ankle_pitch_joint")

            linears[0].weight[0, 3] = s * 10.0                        # projected_gravity_b[0] (pitch)
            linears[0].weight[0, 1] = s * 8.0                         # 0.25 * base_ang_vel_b[1] (pitch rate)
            linears[0].weight[0, q_rel_offset + la_idx] = -s * 4.0    # active ankle stiffness boost for soft G1 5020 motors
            linears[0].weight[0, q_rel_offset + ra_idx] = -s * 4.0
            linears[0].bias[0] = s * 0.12
            linears[0].weight[1, :] = -linears[0].weight[0, :]
            linears[0].bias[1] = -linears[0].bias[0]

            linears[0].weight[2, 4] = -s * 4.0                        # projected_gravity_b[1] (roll)
            linears[0].weight[2, 0] = s * 3.0                         # 0.25 * base_ang_vel_b[0] (roll rate)
            linears[0].weight[3, :] = -linears[0].weight[2, :]

            for mid in linears[1:-1]:
                for c in range(4):
                    mid.weight[c, c] = 1.0

            out_l = linears[-1]
            for j_idx, jn in enumerate(spec.active_joint_names):
                sc = float(spec.active_action_scale[j_idx])
                if "ankle_pitch_joint" in jn:
                    out_l.weight[j_idx, 0] = 0.5 / (s * max(sc, 0.1))
                    out_l.weight[j_idx, 1] = -0.5 / (s * max(sc, 0.1))
                elif "ankle_roll_joint" in jn:
                    out_l.weight[j_idx, 2] = 0.5 / (s * max(sc, 0.1))
                    out_l.weight[j_idx, 3] = -0.5 / (s * max(sc, 0.1))
    torch.save({"model_state_dict": ac.state_dict()}, path)
    return path


def test_01_embodiment_and_retargeting() -> None:
    g1_29 = get_embodiment_spec("g1", 29)
    g1_23 = get_embodiment_spec("g1", 23)
    x2_29 = get_embodiment_spec("x2", 29)
    x2_23 = get_embodiment_spec("x2", 23)

    assert g1_29.num_actions == 29 and g1_23.num_actions == 23
    assert x2_29.num_actions == 29 and x2_23.num_actions == 23
    assert len(g1_23.frozen_indices_in_29) == 6

    q_x2, pos_x2, _ = retarget_g1_to_x2_canonical(
        g1_29.default_joint_pos_29,
        np.array([1.0, 0.0, g1_29.nominal_pelvis_z], dtype=np.float32),
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    assert np.all(q_x2 >= x2_29.joint_lower_29) and np.all(q_x2 <= x2_29.joint_upper_29)
    l_el = CANONICAL_29DOF_JOINTS.index("left_elbow_joint")
    assert abs(float(q_x2[l_el]) - (0.60 - 0.5 * math.pi)) < 1e-4
    assert 0.58 < float(pos_x2[2]) < 0.68
    print("[PASS] Test 01: G1 & Lingxi X2 29/23-DoF specs and analytical kinematic retargeting.")


def test_02_raycast_pytorch_vs_mujoco_isomorphism() -> None:
    spec = get_embodiment_spec("g1", 29)
    model, data, scen = build_arena_mjcf("g1", scenario="mixed_corridor")
    pelvis_pos = np.array([0.80, 0.05, 0.75], dtype=np.float32)
    pelvis_quat = np.array([0.9914449, 0.0, 0.0, 0.1305262], dtype=np.float32)  # ~15 deg yaw

    norm_mj, raw_mj = raycast_mujoco(
        model,
        data,
        pelvis_pos,
        pelvis_quat,
        sensor_height_above_pelvis=float(spec.sensor_offset_torso[2]),
        sensor_forward_offset=float(spec.sensor_offset_torso[0]),
    )
    box_c, box_h = obstacles_to_torch_tensors(scen.obstacles, num_envs=1, device="cpu")
    norm_pt, raw_pt = raycast_boxes_torch(
        torch.tensor(pelvis_pos).unsqueeze(0),
        torch.tensor(pelvis_quat).unsqueeze(0),
        box_c,
        box_h,
        sensor_height_above_pelvis=float(spec.sensor_offset_torso[2]),
        sensor_forward_offset=float(spec.sensor_offset_torso[0]),
    )
    max_err = float(np.max(np.abs(raw_mj - raw_pt[0].numpy())))
    assert max_err < 1e-4, f"Raycaster mismatch between PyTorch and MuJoCo: {max_err}"
    assert norm_mj.shape == (105,)
    print(f"[PASS] Test 02: PyTorch GPU raycaster vs MuJoCo C mj_multiRay isomorphism (max_err={max_err:.2e} m).")


def test_03_3d_overhang_and_narrow_gap_detection() -> None:
    spec = get_embodiment_spec("g1", 29)
    # 1. Suspended overhang at x=1.6m, clearance=0.98m
    m_b, d_b, _ = build_arena_mjcf("g1", scenario="low_overhang")
    pos_b = np.array([0.85, 0.0, 0.75], dtype=np.float32)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    _, raw_b = raycast_mujoco(m_b, d_b, pos_b, quat, float(spec.sensor_offset_torso[2]), float(spec.sensor_offset_torso[0]))
    sum_b = analyze_corridor_clearance_np(raw_b, float(pos_b[2] + spec.sensor_offset_torso[2]))
    assert 0.96 <= sum_b.min_ceiling_z_ahead <= 1.05, f"Unexpected ceiling detection: {sum_b}"
    assert sum_b.front_blocked_dist > 2.5, "Suspended overhang falsely flagged as low floor obstacle!"

    # 2. Narrow gap at x=1.6m, width=0.40m
    m_g, d_g, _ = build_arena_mjcf("g1", scenario="narrow_gap")
    pos_g = np.array([0.85, 0.0, 0.75], dtype=np.float32)
    _, raw_g = raycast_mujoco(m_g, d_g, pos_g, quat, float(spec.sensor_offset_torso[2]), float(spec.sensor_offset_torso[0]))
    sum_g = analyze_corridor_clearance_np(raw_g, float(pos_g[2] + spec.sensor_offset_torso[2]))
    assert 0.36 <= sum_g.narrowest_gap_ahead <= 0.55, f"Unexpected gap width detection: {sum_g}"
    print(
        f"[PASS] Test 03: 3D clearance decoding (overhang_z={sum_b.min_ceiling_z_ahead:.3f}m, "
        f"doorway_gap={sum_g.narrowest_gap_ahead:.3f}m)."
    )


def test_04_observation_builder_isomorphism() -> None:
    for dof in (29, 23):
        spec = get_embodiment_spec("x2", dof_mode=dof)
        D = spec.num_actions
        pos = np.array([0.4, -0.2, 0.62], dtype=np.float32)
        quat = np.array([0.98, 0.05, -0.04, 0.19], dtype=np.float32)
        quat /= np.linalg.norm(quat)
        ang_v = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        proj_g = projected_gravity_from_quat_np(quat)
        q_act = spec.default_active_pos + 0.05
        qd_act = np.full(D, -0.1, dtype=np.float32)
        last_a = np.full(D, 0.2, dtype=np.float32)
        cmd5 = np.array([0.5, 0.1, -0.2, 0.50, 1.0], dtype=np.float32)
        rays = np.linspace(0.2, 1.0, 105, dtype=np.float32)
        goal = np.array([2.5, 0.6], dtype=np.float32)
        ref_r4 = np.array([0.02, 0.0, 0.55, 0.01], dtype=np.float32)
        ref_q = spec.default_active_pos - 0.03

        o_v_np = build_obs_vel_3d_np(spec, ang_v, proj_g, cmd5[:3], q_act, qd_act, last_a)
        o_p_np = build_obs_posture_5d_np(spec, ang_v, proj_g, float(pos[2]), cmd5, q_act, qd_act, last_a)
        o_n_np = build_obs_perceptive_nav_np(spec, pos, quat, ang_v, goal, q_act, qd_act, last_a, rays)
        o_t_np = build_obs_universal_tracker_np(spec, ang_v, proj_g, ref_r4, ref_q, q_act, qd_act, last_a)

        t_ang = torch.tensor(ang_v).unsqueeze(0)
        t_pg = torch.tensor(proj_g).unsqueeze(0)
        t_q = torch.tensor(q_act).unsqueeze(0)
        t_qd = torch.tensor(qd_act).unsqueeze(0)
        t_la = torch.tensor(last_a).unsqueeze(0)
        t_pz = torch.tensor([pos[2]], dtype=torch.float32)
        t_cmd = torch.tensor(cmd5).unsqueeze(0)
        t_gp = torch.tensor(o_n_np[7:10]).unsqueeze(0)
        t_ray = torch.tensor(rays).unsqueeze(0)
        t_r4 = torch.tensor(ref_r4).unsqueeze(0)
        t_rq = torch.tensor(ref_q).unsqueeze(0)

        assert np.max(np.abs(o_v_np - build_obs_torch(spec, "vel_3d", t_ang, t_pg, t_q, t_qd, t_la, cmd=t_cmd)[0].numpy())) < 1e-6
        assert np.max(np.abs(o_p_np - build_obs_torch(spec, "posture_5d", t_ang, t_pg, t_q, t_qd, t_la, pelvis_z=t_pz, cmd=t_cmd)[0].numpy())) < 1e-6
        assert np.max(np.abs(o_n_np - build_obs_torch(spec, "perceptive_nav", t_ang, t_pg, t_q, t_qd, t_la, pelvis_z=t_pz, goal_polar_b=t_gp, rays_3d_norm=t_ray)[0].numpy())) < 1e-6
        assert np.max(np.abs(o_t_np - build_obs_torch(spec, "universal_tracker", t_ang, t_pg, t_q, t_qd, t_la, ref_root_delta_4d=t_r4, ref_joint_pos_active=t_rq)[0].numpy())) < 1e-6
    print("[PASS] Test 04: Bit-exact PyTorch vs NumPy observation isomorphism across all 4 modes & 29/23-DoF.")


class _MockRobotData:
    def __init__(self, default_jpos: torch.Tensor):
        self.default_joint_pos = default_jpos


class _MockRobot:
    """Simulates an IsaacLab BFS-ordered Articulation without launching Omniverse."""

    def __init__(self, spec):
        # Reverse joint order to intentionally stress-test name-based permutation in MotionDataset!
        self.joint_names = list(reversed(CANONICAL_29DOF_JOINTS))
        perm = [CANONICAL_29DOF_JOINTS.index(jn) for jn in self.joint_names]
        self.data = _MockRobotData(torch.tensor(spec.default_joint_pos_29[perm], dtype=torch.float32).unsqueeze(0))
        self.body_names = [spec.pelvis_body_name] + list(spec.key_body_names)

    def find_joints(self, names, preserve_order=True):
        ids = [self.joint_names.index(n) for n in names]
        return ids, [self.joint_names[i] for i in ids]

    def find_bodies(self, names, preserve_order=True):
        if isinstance(names, str):
            names = [names]
        ids = [self.body_names.index(n) for n in names]
        return ids, [self.body_names[i] for i in ids]


class _MockEnv:
    def __init__(self, spec):
        self.scene = {"robot": _MockRobot(spec)}


def test_05_and_06_beyondamp_dataset_and_ampppo_update() -> None:
    spec = get_embodiment_spec("g1", 23)
    files = sorted(str(p) for p in (CHE_ROOT / "data" / "motions" / "g1").glob("*.npz"))
    assert len(files) >= 7

    cfg = MotionDatasetCfg(
        motion_files=files,
        body_names=list(spec.key_body_names),
        amp_obs_terms=[
            "joint_pos_rel",
            "joint_vel_rel",
            "base_lin_vel",
            "base_ang_vel",
            "anchor_height",
            "projected_gravity",
            "posture_onehot",
        ],
        anchor_name=spec.pelvis_body_name,
        joint_names=list(spec.active_joint_names),
        balance_postures=True,
        num_postures=3,
    )
    ds = MotionDataset(cfg, _MockEnv(spec), device="cpu")
    expected_amp_dim = 23 + 23 + 3 + 3 + 1 + 3 + 3  # 59D
    assert ds.observation_dim == expected_amp_dim

    # Verify posture-balanced sampling draws all 3 postures evenly
    idx_t, idx_tp1 = ds.sample_batch(3000)
    sampled_pids = ds.posture_ids[idx_t].numpy()
    for pid in (0, 1, 2):
        frac = float(np.mean(sampled_pids == pid))
        assert 0.25 < frac < 0.42, f"Unbalanced posture sampling for posture {pid}: {frac}"
    print(f"[PASS] Test 05: Enhanced beyondAMP MotionDataset auto-permutation & balanced posture sampling (dim={ds.observation_dim}).")

    # Test 06: Full `rsl_rl_amp` AMPPPO + AMPDiscriminator forward, reward prediction & gradient update
    num_envs, horizon = 16, 8
    obs_dim = get_policy_obs_dim(spec, "posture_5d")
    critic_dim = obs_dim + 9
    act_dim = spec.num_actions

    ac = ActorCritic(obs_dim, critic_dim, act_dim, actor_hidden_dims=[128, 128], critic_hidden_dims=[128, 128])
    disc = AMPDiscriminator(expected_amp_dim * 2, amp_reward_coef=0.5, hidden_layer_sizes=[128, 128], device="cpu", task_reward_lerp=0.5)
    norm = Normalizer(expected_amp_dim)
    alg = AMPPPO(
        ac,
        disc,
        ds,
        norm,
        num_learning_epochs=2,
        num_mini_batches=2,
        learning_rate=5e-4,
        device="cpu",
        min_std=torch.full((act_dim,), 0.05),
    )
    alg.init_storage(num_envs, horizon, [obs_dim], [critic_dim], [act_dim])

    obs = torch.randn(num_envs, obs_dim)
    c_obs = torch.randn(num_envs, critic_dim)
    amp_obs = torch.randn(num_envs, expected_amp_dim)
    for _ in range(horizon):
        actions = alg.act(obs, c_obs, amp_obs)
        assert actions.shape == (num_envs, act_dim)
        next_amp = torch.randn(num_envs, expected_amp_dim)
        task_rew = torch.ones(num_envs) * 0.5
        lerp_r, _, _ = disc.predict_amp_reward(amp_obs, next_amp, task_rew, normalizer=norm)
        dones = torch.zeros(num_envs, dtype=torch.long)
        alg.process_env_step(lerp_r, dones, {"time_outs": torch.zeros(num_envs)}, next_amp)
        amp_obs = next_amp

    alg.compute_returns(c_obs)
    v_loss, s_loss, a_loss, gp_loss, _, _ = alg.update()
    assert all(math.isfinite(x) for x in (v_loss, s_loss, a_loss, gp_loss))
    print(f"[PASS] Test 06: rsl_rl_amp AMPPPO + Discriminator update (amp_loss={a_loss:.4f}, grad_pen={gp_loss:.4f}).")


def test_07_diffusion_motion_generator() -> None:
    spec = get_embodiment_spec("g1", 29)
    ckpt = CHE_ROOT / "outputs" / "ckpts" / "generator_g1_29dof.pt"
    assert ckpt.is_file(), "Expected trained generator_g1_29dof.pt from scripts/train_generator.py"
    gen = SceneConditionedMotionGenerator(spec, cfg=MotionGeneratorCfg(), device="cpu")
    gen.load(str(ckpt))

    # Compare generated target pelvis height under open rays vs low-overhang rays
    m_open, d_open, _ = build_arena_mjcf("g1", scenario="empty")
    m_beam, d_beam, _ = build_arena_mjcf("g1", scenario="low_overhang")
    pos = np.array([0.85, 0.0, spec.nominal_pelvis_z], dtype=np.float32)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    rays_open, _ = raycast_mujoco(m_open, d_open, pos, quat, float(spec.sensor_offset_torso[2]), float(spec.sensor_offset_torso[0]))
    rays_beam, _ = raycast_mujoco(m_beam, d_beam, pos, quat, float(spec.sensor_offset_torso[2]), float(spec.sensor_offset_torso[0]))

    goal_pol = np.array([0.45, 1.0, 0.0], dtype=np.float32)
    t0 = time.perf_counter()
    gen.reset_stream()
    r4_open, _ = gen.step_50hz_tracker_reference(spec.nominal_pelvis_z, spec.default_active_pos, goal_pol, rays_open)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    gen.reset_stream()
    # Feed crouch-approaching context with low-overhang rays
    r4_beam, _ = gen.step_50hz_tracker_reference(spec.nominal_pelvis_z, spec.default_active_pos, goal_pol, rays_beam)
    assert r4_beam[2] < r4_open[2] - 0.04, f"Generator did not lower pelvis height under low overhang ({r4_beam[2]:.3f} vs {r4_open[2]:.3f})"
    print(
        f"[PASS] Test 07: 10Hz Two-Stage Diffusion Generator 4-step DDIM inference "
        f"(open_z={r4_open[2]:.3f}m -> overhang_z={r4_beam[2]:.3f}m, cpu_latency={dt_ms:.2f}ms)."
    )


def test_08_policy_export_and_equivalence() -> None:
    spec = get_embodiment_spec("x2", 23)
    obs_dim = get_policy_obs_dim(spec, "perceptive_nav")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        raw_ckpt = _make_zero_init_checkpoint(tmp_p / "model_0.pt", obs_dim, spec.num_actions)
        # Put non-zero random weights in final layer to test exact numerical parity
        sd = torch.load(raw_ckpt, weights_only=False)
        for k in sd["model_state_dict"]:
            if k.startswith("actor."):
                torch.manual_seed(7)
                sd["model_state_dict"][k] = torch.randn_like(sd["model_state_dict"][k]) * 0.15
        torch.save(sd, raw_ckpt)

        art = export_checkpoint_bundle(raw_ckpt, tmp_p / "exp", "x2", 23, "perceptive_nav")
        fn_raw = load_policy_callable(raw_ckpt, spec, "perceptive_nav")
        fn_jit = load_policy_callable(art["jit"], spec, "perceptive_nav")
        fn_np = load_policy_callable(art["numpy"], spec, "perceptive_nav")

        test_obs = np.random.default_rng(42).standard_normal(obs_dim).astype(np.float32)
        a_raw = fn_raw(test_obs)
        a_jit = fn_jit(test_obs)
        a_np = fn_np(test_obs)
        err_jit = float(np.max(np.abs(a_raw - a_jit)))
        err_np = float(np.max(np.abs(a_raw - a_np)))
        assert err_jit < 1e-5 and err_np < 1e-5
    print(f"[PASS] Test 08: Policy export round-trip parity (jit_err={err_jit:.2e}, numpy_err={err_np:.2e}).")


def test_09_g1_500hz_standing_and_all_4_architectures() -> None:
    spec = get_embodiment_spec("g1", 29)
    gen_ckpt = CHE_ROOT / "outputs" / "ckpts" / "generator_g1_29dof.pt"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        for arch, mode, q_off in (
            ("hierarchical_vel", "vel_3d", 9),
            ("hierarchical_posture", "posture_5d", 14),
            ("single_perceptive", "perceptive_nav", 10),
            ("generator_tracker", "universal_tracker", 10 + spec.num_actions),
        ):
            ckpt = _make_zero_init_checkpoint(
                tmp_p / f"{mode}.pt", get_policy_obs_dim(spec, mode), spec.num_actions, spec=spec, q_rel_offset=q_off
            )
            rep = run_mujoco_sim2sim_episode(
                robot_name="g1",
                dof_mode=29,
                scenario_name="mixed_corridor",
                arch=arch,
                policy_ckpt=ckpt,
                generator_ckpt=gen_ckpt,
                max_steps_50hz=100,  # 2.0 full simulated seconds (1000 physics steps at 500Hz!)
            )
            assert not rep.fallen, f"G1 fell during 500Hz standing/closed-loop test in arch={arch}"
            assert rep.obstacle_contact_steps == 0
    print("[PASS] Test 09: Unitree G1 500Hz MuJoCo dynamic PD standing stability & all 4 policy architectures closed-loop.")


def test_10_g1_mixed_corridor_multiposture_traversal() -> None:
    rep = run_mujoco_sim2sim_episode(
        robot_name="g1",
        dof_mode=29,
        scenario_name="mixed_corridor",
        arch="kinematic_closed_loop",
        max_steps_50hz=1050,
    )
    assert rep.reached_goal, f"G1 did not reach goal in mixed_corridor: final_dist={rep.final_goal_dist:.3f}m"
    assert not rep.fallen
    assert rep.obstacle_contact_steps == 0, f"G1 collided with 3D obstacles ({rep.obstacle_contact_steps} steps)!"
    assert rep.posture_counts["crouch"] > 10, f"G1 never crouched under overhang: {rep.posture_counts}"
    assert rep.posture_counts["sidestep"] > 10, f"G1 never sidestepped through narrow gap: {rep.posture_counts}"
    assert rep.min_head_z < 0.96, f"G1 head did not duck below 0.98m beam: min_head_z={rep.min_head_z:.3f}m"
    print(
        f"[PASS] Test 10: Unitree G1 mixed_corridor traversal -> ZERO collisions, reached goal! "
        f"(min_head_z={rep.min_head_z:.3f}m, postures={rep.posture_counts})"
    )


def test_11_lingxi_x2_standing_and_mixed_corridor_migration() -> None:
    x2_spec = get_embodiment_spec("x2", 23)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = _make_zero_init_checkpoint(
            Path(tmp) / "x2_nav.pt", get_policy_obs_dim(x2_spec, "perceptive_nav"), x2_spec.num_actions, spec=x2_spec, q_rel_offset=10
        )
        rep_dyn = run_mujoco_sim2sim_episode(
            robot_name="x2",
            dof_mode=23,
            scenario_name="mixed_corridor",
            arch="single_perceptive",
            policy_ckpt=ckpt,
            max_steps_50hz=100,  # 2.0s (1000 physics steps at 500Hz)
        )
        assert not rep_dyn.fallen, f"AgiBot Lingxi X2 fell during 500Hz PD standing test (min_z={rep_dyn.min_pelvis_z:.3f}m)"

    rep_nav = run_mujoco_sim2sim_episode(
        robot_name="x2",
        dof_mode=29,
        scenario_name="mixed_corridor",
        arch="kinematic_closed_loop",
        max_steps_50hz=1050,
    )
    assert rep_nav.reached_goal, f"Lingxi X2 did not reach goal: final_dist={rep_nav.final_goal_dist:.3f}m"
    assert rep_nav.obstacle_contact_steps == 0, f"Lingxi X2 collided with obstacles ({rep_nav.obstacle_contact_steps})!"
    assert rep_nav.posture_counts["crouch"] > 10 and rep_nav.posture_counts["sidestep"] > 10
    print(
        f"[PASS] Test 11: AgiBot Lingxi X2 500Hz PD standing & mixed_corridor zero-collision migration! "
        f"(min_head_z={rep_nav.min_head_z:.3f}m, postures={rep_nav.posture_counts})"
    )


def test_12_lingxi_x2_deploy_safety_supervisor_and_purity() -> None:
    x2_spec = get_embodiment_spec("x2", 23)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        raw_ckpt = _make_zero_init_checkpoint(tmp_p / "x2_raw.pt", get_policy_obs_dim(x2_spec, "perceptive_nav"), 23)
        art = export_checkpoint_bundle(raw_ckpt, tmp_p / "exp", "x2", 23, "perceptive_nav")

        ctrl = LingxiX2DeployController(
            policy_ckpt=art["numpy"],
            dof_mode=23,
            obs_mode="perceptive_nav",
            boot_ramp_seconds=0.20,  # 10 ticks at 50Hz
        )
        q_meas = np.zeros(len(X2_SDK_31DOF_MOTOR_NAMES), dtype=np.float32)
        dq_meas = np.zeros_like(q_meas)
        quat_up = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        gyro = np.zeros(3, dtype=np.float32)

        # 1. Boot ramp phase
        cmd1 = ctrl.step(q_meas, dq_meas, quat_up, gyro)
        assert cmd1.state == DeployState.BOOT_RAMP
        for _ in range(10):
            cmd_act = ctrl.step(q_meas, dq_meas, quat_up, gyro)
        assert cmd_act.state == DeployState.ACTIVE_POLICY
        assert float(np.max(cmd_act.kp_sdk)) > 50.0

        # 2. Simulate 55-deg tilt fall -> must instantaneously trip DAMPING_ESTOP with Kp == 0!
        tilt_rad = math.radians(55.0)
        quat_fall = np.array([math.cos(0.5 * tilt_rad), math.sin(0.5 * tilt_rad), 0.0, 0.0], dtype=np.float32)
        cmd_estop = ctrl.step(q_meas, dq_meas, quat_fall, gyro)
        assert cmd_estop.state == DeployState.DAMPING_ESTOP
        assert float(np.max(cmd_estop.kp_sdk)) == 0.0 and float(np.min(cmd_estop.kd_sdk)) > 0.0

    # Source purity audit: ensure no `.py` training/source script hardcodes `trainreg` execution hooks
    for py_file in (CHE_ROOT / "scripts").rglob("*.py"):
        txt = py_file.read_text(encoding="utf-8")
        assert "Personal training key" not in txt
        assert "dengji.txt" not in txt
    print("[PASS] Test 12: Lingxi X2 deploy safety state machine (BOOT -> ACTIVE -> DAMPING_ESTOP) & source purity audit.")


def main() -> None:
    test_01_embodiment_and_retargeting()
    test_02_raycast_pytorch_vs_mujoco_isomorphism()
    test_03_3d_overhang_and_narrow_gap_detection()
    test_04_observation_builder_isomorphism()
    test_05_and_06_beyondamp_dataset_and_ampppo_update()
    test_07_diffusion_motion_generator()
    test_08_policy_export_and_equivalence()
    test_09_g1_500hz_standing_and_all_4_architectures()
    test_10_g1_mixed_corridor_multiposture_traversal()
    test_11_lingxi_x2_standing_and_mixed_corridor_migration()
    test_12_lingxi_x2_deploy_safety_supervisor_and_purity()
    print("\nALL 12 CHE MULTI-POSTURE HUMANOID NAVIGATION & SIM2SIM TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
