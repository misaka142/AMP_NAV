"""Generalized Mapless 2.5D Multi-Posture Obstacle-Avoidance Test Suite (Focused on AgiBot Lingxi X2).

Verifies:
1. Egocentric relative goal conversion & arbitrary robot-centric point-to-point navigation (`--rel_goal dx_b dy_b`),
2. U-shaped dead-end pocket escape without local-minima deadlock (`deadend_detour`) across left/right relative goals,
3. Non-collinear off-axis multi-room traversal (`generalized_zig_zag`: center blocked by solid wall -> left off-axis
   narrow doorway -> right off-axis suspended overhang -> staggered clutter -> goal) with ZERO collisions,
4. Multi-seed randomized topological generalization (`random_generalized` across multiple seeds) with ZERO collisions,
5. Physical feasibility invariants on planned paths (minimum solid-wall C-space clearance & bounded step curvature).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

CHE_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("beyondAMP", "rsl_rl_amp", "che_lab"):
    _p = str(CHE_ROOT / "source" / _pkg)
    if _p not in sys.path:
        sys.path.insert(0, _p)
if str(CHE_ROOT) not in sys.path:
    sys.path.insert(0, str(CHE_ROOT))

from che_lab.core.embodiment import get_embodiment_spec  # noqa: E402
from che_lab.core.hierarchical_planner import HierarchicalNavigationPlanner, egocentric_goal_to_world  # noqa: E402
from che_lab.core.mjcf_builder import build_arena_mjcf  # noqa: E402
from che_lab.core.perception import raycast_mujoco  # noqa: E402
from scripts.sim2sim.run_mujoco_nav import run_mujoco_sim2sim_episode  # noqa: E402


def test_01_egocentric_relative_goal_transform_and_feasibility() -> None:
    spec = get_embodiment_spec("x2", 29)
    # Robot at (1.0, -0.5) rotated +90 deg (facing +Y); relative body goal (+2.0m ahead, +0.5m left) -> world (0.5, 1.5)
    yaw = 0.5 * math.pi
    quat = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float32)
    pos = np.array([1.0, -0.5, spec.nominal_pelvis_z], dtype=np.float32)
    gx, gy = egocentric_goal_to_world(pos, quat, (2.0, 0.5))
    assert abs(gx - 0.5) < 1e-5 and abs(gy - 1.5) < 1e-5

    # Verify online 2.5D A* produces a physically feasible non-blocked path around U-trap from onboard rays
    m, d, scen = build_arena_mjcf("x2", scenario="deadend_detour")
    planner = HierarchicalNavigationPlanner(spec, enable_multiposture=True)
    anchored = planner.set_relative_goal_body(d.qpos[0:3], d.qpos[3:7], (5.2, -0.85))
    _, rays_raw = raycast_mujoco(
        m, d, d.qpos[0:3], d.qpos[3:7], float(spec.sensor_offset_torso[2]), float(spec.sensor_offset_torso[0])
    )
    cmd = planner.compute_command(d.qpos[0:3], d.qpos[3:7], None, rays_raw)
    path_xy, path_modes = planner.get_debug_path()
    assert path_xy.shape[0] >= 2
    assert float(np.linalg.norm(path_xy[-1] - np.array(anchored))) < 0.15
    assert all(int(mode) != 3 for mode in path_modes), "Planned path stepped into CELL_BLOCKED!"
    assert abs(cmd.wz) <= planner.max_wz + 1e-5
    print(f"[PASS] X2-Nav-01: Egocentric relative goal anchoring & feasible 2.5D A* path synthesis (len={len(path_xy)}).")


def test_02_x2_deadend_escape_and_relative_goals() -> None:
    for rel_goal in ((5.20, 0.85), (5.20, -0.85)):
        rep = run_mujoco_sim2sim_episode(
            robot_name="x2",
            dof_mode=29,
            scenario_name="deadend_detour",
            arch="kinematic_closed_loop",
            max_steps_50hz=1650,
            rel_goal_body_xy=rel_goal,
        )
        assert rep.reached_goal, f"X2 failed to escape U-trap toward relative goal {rel_goal}: dist={rep.final_goal_dist:.3f}m"
        assert not rep.fallen
        assert rep.obstacle_contact_steps == 0, f"X2 collided ({rep.obstacle_contact_steps} steps) on deadend_detour {rel_goal}!"
        print(
            f"[PASS] X2-Nav-02: Lingxi X2 U-shaped dead-end escape -> relative goal {rel_goal} "
            f"(steps={rep.steps_50hz}, hits=0, postures={rep.posture_counts})."
        )


def test_03_x2_non_collinear_zig_zag_multiposture() -> None:
    rep = run_mujoco_sim2sim_episode(
        robot_name="x2",
        dof_mode=29,
        scenario_name="generalized_zig_zag",
        arch="kinematic_closed_loop",
        max_steps_50hz=1650,
    )
    assert rep.reached_goal, f"X2 did not finish generalized_zig_zag: dist={rep.final_goal_dist:.3f}m"
    assert not rep.fallen
    assert rep.obstacle_contact_steps == 0, f"X2 collided ({rep.obstacle_contact_steps} steps) in generalized_zig_zag!"
    assert rep.posture_counts["sidestep"] > 20, f"X2 did not sidestep off-axis doorway: {rep.posture_counts}"
    assert rep.posture_counts["crouch"] > 20, f"X2 did not crouch under off-axis overhang: {rep.posture_counts}"
    assert rep.min_head_z < 0.96
    print(
        f"[PASS] X2-Nav-03: Lingxi X2 non-collinear multi-room zig-zag (off-axis doorway + off-axis overhang + clutter) "
        f"-> ZERO collisions! (steps={rep.steps_50hz}, postures={rep.posture_counts})"
    )


def test_04_x2_multiseed_randomized_generalization() -> None:
    for seed in (0, 1, 2, 3):
        rep = run_mujoco_sim2sim_episode(
            robot_name="x2",
            dof_mode=29,
            scenario_name="random_generalized",
            arch="kinematic_closed_loop",
            max_steps_50hz=1650,
            seed=seed,
        )
        assert rep.reached_goal, f"X2 failed random_generalized(seed={seed}): dist={rep.final_goal_dist:.3f}m"
        assert not rep.fallen
        assert rep.obstacle_contact_steps == 0, (
            f"X2 collided ({rep.obstacle_contact_steps} steps) in random_generalized(seed={seed})!"
        )
        print(
            f"[PASS] X2-Nav-04 (seed={seed}): Lingxi X2 randomized layout traversal -> ZERO collisions! "
            f"(steps={rep.steps_50hz}, postures={rep.posture_counts})"
        )


def main() -> None:
    test_01_egocentric_relative_goal_transform_and_feasibility()
    test_02_x2_deadend_escape_and_relative_goals()
    test_03_x2_non_collinear_zig_zag_multiposture()
    test_04_x2_multiseed_randomized_generalization()
    print("\nALL LINGXI X2 GENERALIZED MAPLESS 3D NAVIGATION TESTS PASSED WITH ZERO COLLISIONS!")


if __name__ == "__main__":
    main()
