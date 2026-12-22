"""MuJoCo Multi-Robot & Multi-Posture Obstacle Arena Builder (Unitree G1 & AgiBot Lingxi X2).

Builds standalone MuJoCo MJCF scenes with:
1. Unitree G1 29-DoF (converted cleanly from official URDF + CAD inertias + STL meshes + `<motor>` actuators)
   OR AgiBot Lingxi X2 Ultra (loaded from official `x2_ultra.xml` with full STL meshes and `<motor>` actuators).
2. Procedural 3D obstacle courses for multi-posture navigation verification:
   - `empty`: flat ground plane
   - `pillars_flat`: multi-pillar field for Phase 1 hierarchical upright obstacle avoidance
   - `narrow_gap`: narrow vertical doorway (`gap_width=0.40 m`) requiring 90-deg turn + tucked-arm sidestepping
   - `low_overhang`: suspended horizontal lintel (`beam_clearance=0.98 m`) requiring crouch-walking
   - `mixed_corridor`: full 3-stage obstacle course (low overhang -> narrow doorway -> staggered pillars -> goal)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .embodiment import CANONICAL_29DOF_JOINTS, CHE_ROOT, EmbodimentSpec, get_embodiment_spec


@dataclass(frozen=True)
class ObstacleBox:
    """Axis-aligned 3D box obstacle in world coordinates."""

    name: str
    center_xyz: tuple[float, float, float]
    half_extents_xyz: tuple[float, float, float]
    rgba: tuple[float, float, float, float] = (0.75, 0.32, 0.22, 1.0)


@dataclass(frozen=True)
class NavigationScenario:
    """Complete geometric specification of an obstacle-avoidance navigation task."""

    name: str
    start_xy: tuple[float, float]
    goal_xy: tuple[float, float]
    obstacles: tuple[ObstacleBox, ...]


ALL_SCENARIO_NAMES: tuple[str, ...] = (
    "empty",
    "pillars_flat",
    "low_overhang",
    "narrow_gap",
    "mixed_corridor",
    "generalized_zig_zag",
    "deadend_detour",
    "random_generalized",
)


def _build_partition_with_opening(
    prefix: str,
    x_center: float,
    y_open_center: float,
    opening_kind: str,
    y_arena_half: float = 2.05,
    wall_half_x: float = 0.20,
    gap_width: float = 0.44,
    beam_clearance: float = 0.98,
) -> list[ObstacleBox]:
    """Build a full-width partition wall at `x_center` with an off-axis narrow doorway or low overhang tunnel."""
    boxes: list[ObstacleBox] = []
    half_open = 0.5 * gap_width if opening_kind == "narrow_gap" else 0.65
    y_lo = y_open_center - half_open
    y_hi = y_open_center + half_open
    wall_rgba = (0.76, 0.29, 0.28, 1.0) if opening_kind == "narrow_gap" else (0.44, 0.46, 0.50, 1.0)

    # Right solid wall segment: `[-y_arena_half, y_lo]`
    if y_lo > -y_arena_half + 0.06:
        seg_hy = 0.5 * (y_lo - (-y_arena_half))
        seg_cy = -y_arena_half + seg_hy
        boxes.append(ObstacleBox(f"{prefix}_wall_r", (x_center, seg_cy, 0.85), (wall_half_x, seg_hy, 0.85), wall_rgba))

    # Left solid wall segment: `[y_hi, +y_arena_half]`
    if y_arena_half > y_hi + 0.06:
        seg_hy = 0.5 * (y_arena_half - y_hi)
        seg_cy = y_hi + seg_hy
        boxes.append(ObstacleBox(f"{prefix}_wall_l", (x_center, seg_cy, 0.85), (wall_half_x, seg_hy, 0.85), wall_rgba))

    if opening_kind == "low_overhang":
        beam_hh = 0.22
        beam_z = beam_clearance + beam_hh
        boxes.append(
            ObstacleBox(
                f"{prefix}_beam",
                (x_center, y_open_center, beam_z),
                (wall_half_x + 0.05, half_open + 0.04, beam_hh),
                (0.88, 0.55, 0.16, 1.0),
            )
        )
    return boxes


def ensure_goal_outside_obstacles(
    obstacles: tuple[ObstacleBox, ...] | list[ObstacleBox],
    goal_xy: tuple[float, float],
    margin: float = 0.34,
) -> tuple[float, float]:
    """Nudge a user-specified goal out of solid floor-standing wall boxes if placed inside an obstacle."""
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    for _ in range(4):
        adjusted = False
        for ob in obstacles:
            cx, cy, cz = ob.center_xyz
            hx, hy, hz = ob.half_extents_xyz
            # Ignore high suspended beams whose bottom is above crouch height
            if (cz - hz) > 0.85:
                continue
            dx = gx - cx
            dy = gy - cy
            ex = hx + margin - abs(dx)
            ey = hy + margin - abs(dy)
            if ex > 0.0 and ey > 0.0:
                if ex < ey:
                    gx = cx + math.copysign(hx + margin, dx if abs(dx) > 1e-4 else -1.0)
                else:
                    gy = cy + math.copysign(hy + margin, dy if abs(dy) > 1e-4 else 1.0)
                adjusted = True
        if not adjusted:
            break
    return (gx, gy)


def build_navigation_scenario(
    scenario_name: str = "mixed_corridor",
    gap_width: float = 0.44,
    beam_clearance: float = 0.98,
    seed: int = 0,
    goal_override_xy: tuple[float, float] | None = None,
) -> NavigationScenario:
    """Create standard or generalized multi-room/off-axis 3D obstacle scenarios for G1 and Lingxi X2."""
    scen: NavigationScenario | None = None

    if scenario_name == "empty":
        scen = NavigationScenario("empty", (0.0, 0.0), (3.0, 0.0), ())

    elif scenario_name == "pillars_flat":
        obs = (
            ObstacleBox("pillar_1", (1.4, 0.05, 0.75), (0.20, 0.20, 0.75), (0.28, 0.52, 0.78, 1.0)),
            ObstacleBox("pillar_2", (2.6, -0.42, 0.75), (0.22, 0.22, 0.75), (0.28, 0.52, 0.78, 1.0)),
            ObstacleBox("pillar_3", (2.6, 0.52, 0.75), (0.22, 0.22, 0.75), (0.28, 0.52, 0.78, 1.0)),
            ObstacleBox("pillar_4", (3.7, 0.00, 0.75), (0.20, 0.20, 0.75), (0.28, 0.52, 0.78, 1.0)),
        )
        scen = NavigationScenario("pillars_flat", (0.0, 0.0), (4.8, 0.0), obs)

    elif scenario_name == "low_overhang":
        beam_half_h = 0.22
        beam_z = beam_clearance + beam_half_h
        obs = (
            ObstacleBox("overhang_beam", (1.6, 0.0, beam_z), (0.28, 1.35, beam_half_h), (0.88, 0.55, 0.16, 1.0)),
            ObstacleBox("overhang_post_l", (1.6, 1.45, 0.85), (0.28, 0.15, 0.85), (0.45, 0.45, 0.48, 1.0)),
            ObstacleBox("overhang_post_r", (1.6, -1.45, 0.85), (0.28, 0.15, 0.85), (0.45, 0.45, 0.48, 1.0)),
            ObstacleBox("corridor_wall_l", (1.6, 1.65, 0.85), (2.2, 0.08, 0.85), (0.38, 0.40, 0.44, 1.0)),
            ObstacleBox("corridor_wall_r", (1.6, -1.65, 0.85), (2.2, 0.08, 0.85), (0.38, 0.40, 0.44, 1.0)),
        )
        scen = NavigationScenario("low_overhang", (0.0, 0.0), (3.1, 0.0), obs)

    elif scenario_name == "narrow_gap":
        wall_half_y = 0.75
        y_center = 0.5 * gap_width + wall_half_y
        obs = (
            ObstacleBox("gap_wall_l", (1.6, y_center, 0.85), (0.24, wall_half_y, 0.85), (0.78, 0.28, 0.28, 1.0)),
            ObstacleBox("gap_wall_r", (1.6, -y_center, 0.85), (0.24, wall_half_y, 0.85), (0.78, 0.28, 0.28, 1.0)),
        )
        scen = NavigationScenario("narrow_gap", (0.0, 0.0), (3.0, 0.0), obs)

    elif scenario_name == "mixed_corridor":
        beam_half_h = 0.22
        beam_z = beam_clearance + beam_half_h
        wall_half_y = 0.68
        y_gap = 0.5 * gap_width + wall_half_y
        obs = (
            ObstacleBox("bound_l", (3.4, 1.55, 0.85), (4.0, 0.08, 0.85), (0.38, 0.40, 0.44, 1.0)),
            ObstacleBox("bound_r", (3.4, -1.55, 0.85), (4.0, 0.08, 0.85), (0.38, 0.40, 0.44, 1.0)),
            ObstacleBox("stage1_beam", (1.6, 0.0, beam_z), (0.26, 1.45, beam_half_h), (0.88, 0.55, 0.16, 1.0)),
            ObstacleBox("stage2_gap_l", (3.4, y_gap, 0.85), (0.22, wall_half_y, 0.85), (0.78, 0.28, 0.28, 1.0)),
            ObstacleBox("stage2_gap_r", (3.4, -y_gap, 0.85), (0.22, wall_half_y, 0.85), (0.78, 0.28, 0.28, 1.0)),
            ObstacleBox("stage3_pillar", (5.25, 0.05, 0.75), (0.22, 0.22, 0.75), (0.28, 0.52, 0.78, 1.0)),
        )
        scen = NavigationScenario("mixed_corridor", (0.0, 0.0), (6.6, 0.0), obs)

    elif scenario_name == "generalized_zig_zag":
        # Non-collinear multi-room layout: center blocked by solid wall -> find left off-axis narrow doorway (+1.05m) ->
        # cross diagonally to right off-axis suspended overhang (-0.90m) -> weave past staggered pillars to goal!
        y_half = 2.05
        obs_list: list[ObstacleBox] = [
            ObstacleBox("arena_l", (3.3, y_half + 0.08, 0.85), (4.2, 0.08, 0.85), (0.36, 0.38, 0.42, 1.0)),
            ObstacleBox("arena_r", (3.3, -(y_half + 0.08), 0.85), (4.2, 0.08, 0.85), (0.36, 0.38, 0.42, 1.0)),
            ObstacleBox("arena_back", (-0.82, 0.0, 0.85), (0.08, y_half + 0.16, 0.85), (0.36, 0.38, 0.42, 1.0)),
            ObstacleBox("arena_front", (7.42, 0.0, 0.85), (0.08, y_half + 0.16, 0.85), (0.36, 0.38, 0.42, 1.0)),
        ]
        obs_list.extend(
            _build_partition_with_opening(
                "p1_door", x_center=1.95, y_open_center=1.05, opening_kind="narrow_gap", y_arena_half=y_half, gap_width=gap_width
            )
        )
        obs_list.extend(
            _build_partition_with_opening(
                "p2_beam",
                x_center=4.20,
                y_open_center=-0.90,
                opening_kind="low_overhang",
                y_arena_half=y_half,
                beam_clearance=beam_clearance,
            )
        )
        obs_list.append(ObstacleBox("clutter_1", (5.60, -0.45, 0.75), (0.20, 0.20, 0.75), (0.28, 0.52, 0.78, 1.0)))
        obs_list.append(ObstacleBox("clutter_2", (5.65, 0.65, 0.75), (0.22, 0.22, 0.75), (0.28, 0.52, 0.78, 1.0)))
        scen = NavigationScenario("generalized_zig_zag", (0.0, 0.0), (6.60, 0.30), tuple(obs_list))

    elif scenario_name == "deadend_detour":
        # U-shaped dead-end pocket directly ahead (traps any pure potential field!) flanked by two posture options:
        # Left flank (`y = +1.35m`): 0.44m narrow doorway shortcut; Right flank (`y = -1.35m`): 0.98m low overhang!
        y_half = 2.05
        beam_hh = 0.22
        beam_z = beam_clearance + beam_hh
        obs_list = [
            ObstacleBox("arena_l", (2.7, y_half + 0.08, 0.85), (3.6, 0.08, 0.85), (0.36, 0.38, 0.42, 1.0)),
            ObstacleBox("arena_r", (2.7, -(y_half + 0.08), 0.85), (3.6, 0.08, 0.85), (0.36, 0.38, 0.42, 1.0)),
            ObstacleBox("arena_back", (-0.82, 0.0, 0.85), (0.08, y_half + 0.16, 0.85), (0.36, 0.38, 0.42, 1.0)),
            ObstacleBox("arena_front", (6.22, 0.0, 0.85), (0.08, y_half + 0.16, 0.85), (0.36, 0.38, 0.42, 1.0)),
            # U-shaped dead-end trap centered on y=0
            ObstacleBox("utrap_back", (2.05, 0.0, 0.85), (0.18, 0.74, 0.85), (0.48, 0.44, 0.42, 1.0)),
            ObstacleBox("utrap_wing_l", (1.50, 0.66, 0.85), (0.42, 0.08, 0.85), (0.48, 0.44, 0.42, 1.0)),
            ObstacleBox("utrap_wing_r", (1.50, -0.66, 0.85), (0.42, 0.08, 0.85), (0.48, 0.44, 0.42, 1.0)),
            # Left wing narrow doorway between y=+0.74 (utrap_back) and outer wall: gap centered at y=+1.36 (width 0.44m)
            ObstacleBox("left_door_in", (2.05, 0.94, 0.85), (0.18, 0.20, 0.85), (0.76, 0.29, 0.28, 1.0)),
            ObstacleBox("left_door_out", (2.05, 1.815, 0.85), (0.18, 0.235, 0.85), (0.76, 0.29, 0.28, 1.0)),
            # Right wing low overhang spanning y in [-2.05, -0.74]
            ObstacleBox("right_beam", (2.05, -1.395, beam_z), (0.24, 0.66, beam_hh), (0.88, 0.55, 0.16, 1.0)),
            # Downstream pillar
            ObstacleBox("rear_pillar", (3.75, 0.15, 0.75), (0.22, 0.22, 0.75), (0.28, 0.52, 0.78, 1.0)),
        ]
        scen = NavigationScenario("deadend_detour", (0.0, 0.0), (5.20, -0.65), tuple(obs_list))

    elif scenario_name == "random_generalized":
        # Parameterized randomized multi-partition + clutter generator guaranteeing at least one feasible 3D path!
        rng = np.random.default_rng(int(seed))
        y_half = 2.05
        x1 = float(rng.uniform(1.80, 2.15))
        x2 = float(rng.uniform(4.05, 4.40))
        side_sign = 1.0 if int(rng.integers(0, 2)) == 0 else -1.0
        y1 = side_sign * float(rng.uniform(0.55, 1.15))
        y2 = -side_sign * float(rng.uniform(0.55, 1.10))
        kinds = ["narrow_gap", "low_overhang"] if int(rng.integers(0, 2)) == 0 else ["low_overhang", "narrow_gap"]

        obs_list = [
            ObstacleBox("arena_l", (3.3, y_half + 0.08, 0.85), (4.2, 0.08, 0.85), (0.36, 0.38, 0.42, 1.0)),
            ObstacleBox("arena_r", (3.3, -(y_half + 0.08), 0.85), (4.2, 0.08, 0.85), (0.36, 0.38, 0.42, 1.0)),
            ObstacleBox("arena_back", (-0.82, 0.0, 0.85), (0.08, y_half + 0.16, 0.85), (0.36, 0.38, 0.42, 1.0)),
            ObstacleBox("arena_front", (7.42, 0.0, 0.85), (0.08, y_half + 0.16, 0.85), (0.36, 0.38, 0.42, 1.0)),
        ]
        obs_list.extend(
            _build_partition_with_opening(
                "rand_p1", x_center=x1, y_open_center=y1, opening_kind=kinds[0], y_arena_half=y_half, gap_width=gap_width, beam_clearance=beam_clearance
            )
        )
        obs_list.extend(
            _build_partition_with_opening(
                "rand_p2", x_center=x2, y_open_center=y2, opening_kind=kinds[1], y_arena_half=y_half, gap_width=gap_width, beam_clearance=beam_clearance
            )
        )
        gx = float(rng.uniform(6.25, 6.70))
        gy = float(rng.uniform(-1.05, 1.05))
        px = float(rng.uniform(5.45, 5.70))
        py = float(np.clip(0.5 * (y2 + gy) + float(rng.uniform(-0.20, 0.20)), -1.10, 1.10))
        if math.hypot(gx - px, gy - py) > 0.75 and math.hypot(px - x2, py - y2) > 1.25:
            obs_list.append(ObstacleBox("rand_pillar", (px, py, 0.75), (0.20, 0.20, 0.75), (0.28, 0.52, 0.78, 1.0)))
        scen = NavigationScenario("random_generalized", (0.0, 0.0), (gx, gy), tuple(obs_list))

    else:
        raise ValueError(f"Unknown scenario_name '{scenario_name}'. Supported: {ALL_SCENARIO_NAMES}")

    if goal_override_xy is not None:
        safe_g = ensure_goal_outside_obstacles(scen.obstacles, goal_override_xy, margin=0.35)
        scen = NavigationScenario(scen.name, scen.start_xy, safe_g, scen.obstacles)
    return scen


def _ensure_g1_base_mjcf(g1_dir: Path, spec: EmbodimentSpec) -> Path:
    """Convert official G1 29-DoF URDF into a clean standalone MuJoCo XML with freejoint & motors."""
    out_xml = g1_dir / "g1_29dof_che.xml"
    if out_xml.is_file():
        return out_xml

    urdf_path = g1_dir / "g1_29dof_rev_1_0_with_rubber_hand.urdf"
    urdf_text = urdf_path.read_text(encoding="utf-8")
    # Strip `meshes/` prefix because MuJoCo URDF compiler strips directories when meshdir is set
    urdf_fixed = urdf_text.replace('filename="meshes/', 'filename="')

    root = ET.fromstring(urdf_fixed)
    mujoco_tag = root.find("mujoco")
    if mujoco_tag is None:
        mujoco_tag = ET.Element("mujoco")
        root.insert(0, mujoco_tag)
    for old_comp in list(mujoco_tag.findall("compiler")):
        mujoco_tag.remove(old_comp)
    ET.SubElement(
        mujoco_tag,
        "compiler",
        attrib={
            "meshdir": str((g1_dir / "meshes").resolve()).replace("\\", "/"),
            "balanceinertia": "true",
            "discardvisual": "false",
            "fusestatic": "false",
        },
    )

    tmp_urdf = g1_dir / "_tmp_g1_compile.urdf"
    tmp_urdf.write_bytes(ET.tostring(root, encoding="utf-8"))
    try:
        m_tmp = mujoco.MjModel.from_xml_path(str(tmp_urdf))
        mujoco.mj_saveLastXML(str(out_xml), m_tmp)
    finally:
        if tmp_urdf.exists():
            tmp_urdf.unlink()

    # Post-process compiled MJCF: add meshdir, floating freejoint on pelvis, joint armature, and 29 torque motors
    mj_tree = ET.parse(out_xml)
    mj_root = mj_tree.getroot()

    compiler = mj_root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(mj_root, "compiler")
    compiler.set("angle", "radian")
    compiler.set("meshdir", "meshes")

    option = mj_root.find("option")
    if option is None:
        option = ET.SubElement(mj_root, "option")
    option.set("timestep", "0.002")

    worldbody = mj_root.find("worldbody")
    assert worldbody is not None
    # Wrap top-level geoms/bodies into `<body name="pelvis" pos="0 0 0.793">` if compiled as root bodyless geoms
    pelvis = worldbody.find("body[@name='pelvis']")
    if pelvis is None:
        pelvis = ET.Element("body", attrib={"name": "pelvis", "pos": "0 0 0.793"})
        pelvis_inert = ET.SubElement(
            pelvis,
            "inertial",
            attrib={
                "pos": "0 0 -0.07605",
                "mass": "3.813",
                "diaginertia": "0.010549 0.0093089 0.0079184",
            },
        )
        _ = pelvis_inert
        ET.SubElement(pelvis, "freejoint", attrib={"name": "floating_base_joint"})
        children = list(worldbody)
        for ch in children:
            worldbody.remove(ch)
            pelvis.append(ch)
        worldbody.append(pelvis)
    else:
        if pelvis.find("freejoint") is None:
            pelvis.insert(0, ET.Element("freejoint", attrib={"name": "floating_base_joint"}))

    # Disable internal mesh self-collision explosion while preserving clean foot/capsule ground & obstacle contacts
    for geom in worldbody.iter("geom"):
        geom.set("contype", "0")
        geom.set("conaffinity", "0")

    # Add clean collision primitives on feet, knees, pelvis, torso, head, shoulders, elbows, hands
    collision_specs = [
        ("pelvis", "sphere", "0.10", "0 0 -0.04"),
        ("torso_link", "capsule", "0.11 0.12", "0 0 0.16"),
        ("torso_link", "sphere", "0.095", "0.01 0 0.40"),  # head collision sphere (z ~ 1.26m upright!)
        ("left_ankle_roll_link", "box", "0.10 0.04 0.015", "0.035 0 -0.020"),
        ("right_ankle_roll_link", "box", "0.10 0.04 0.015", "0.035 0 -0.020"),
        ("left_shoulder_roll_link", "sphere", "0.055", "0 0.02 -0.03"),
        ("right_shoulder_roll_link", "sphere", "0.055", "0 -0.02 -0.03"),
        ("left_elbow_link", "capsule", "0.04 0.07", "0.06 0 0"),
        ("right_elbow_link", "capsule", "0.04 0.07", "0.06 0 0"),
    ]
    body_lookup = {b.attrib.get("name"): b for b in worldbody.iter("body")}
    for bname, gtype, gsize, gpos in collision_specs:
        b_el = body_lookup.get(bname)
        if b_el is not None:
            ET.SubElement(
                b_el,
                "geom",
                attrib={
                    "name": f"col_{bname}_{gpos.replace(' ', '_')}",
                    "type": gtype,
                    "size": gsize,
                    "pos": gpos,
                    "contype": "1",
                    "conaffinity": "1",
                    "friction": "1.0 0.005 0.0001",
                    "rgba": "0.2 0.7 0.4 0.0",
                },
            )

    # Set motor armature on the 29 joints & add `<actuator>` torque motors
    arm_map = {jn: float(spec.armature_29[i]) for i, jn in enumerate(CANONICAL_29DOF_JOINTS)}
    eff_map = {jn: float(spec.effort_limit_29[i]) for i, jn in enumerate(CANONICAL_29DOF_JOINTS)}
    for j_el in worldbody.iter("joint"):
        jn = j_el.attrib.get("name", "")
        if jn in arm_map:
            j_el.set("armature", f"{arm_map[jn]:.6f}")
            j_el.set("damping", "0.05")

    act_el = mj_root.find("actuator")
    if act_el is not None:
        mj_root.remove(act_el)
    act_el = ET.SubElement(mj_root, "actuator")
    for jn in CANONICAL_29DOF_JOINTS:
        lim = eff_map[jn]
        ET.SubElement(
            act_el,
            "motor",
            attrib={
                "name": f"motor_{jn}",
                "joint": jn,
                "ctrlrange": f"{-lim:.2f} {lim:.2f}",
                "ctrllimited": "true",
            },
        )

    mj_tree.write(out_xml, encoding="utf-8", xml_declaration=True)
    return out_xml


def build_arena_mjcf(
    robot_name: str = "g1",
    scenario: NavigationScenario | str = "mixed_corridor",
    sim_dt: float = 0.002,
    descriptions_root: Path | None = None,
    seed: int = 0,
    goal_override_xy: tuple[float, float] | None = None,
    head_guard_radius: float | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData, NavigationScenario]:
    """Compile a complete MuJoCo `MjModel` & `MjData` with ground, robot, obstacles, and goal marker."""
    desc_root = descriptions_root or (CHE_ROOT / "descriptions" / "robots")
    spec = get_embodiment_spec(robot_name, dof_mode=29)
    scen = (
        build_navigation_scenario(scenario, seed=seed, goal_override_xy=goal_override_xy)
        if isinstance(scenario, str)
        else scenario
    )

    if spec.robot_name == "g1":
        robot_dir = desc_root / "g1"
        base_xml_path = _ensure_g1_base_mjcf(robot_dir, spec)
    else:
        robot_dir = desc_root / "x2_ultra"
        base_xml_path = robot_dir / "x2_ultra.xml"

    tree = ET.parse(base_xml_path)
    root = tree.getroot()

    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.set("meshdir", str((robot_dir / "meshes").resolve()).replace("\\", "/"))

    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("timestep", f"{sim_dt:.5f}")

    worldbody = root.find("worldbody")
    assert worldbody is not None

    if head_guard_radius is not None:
        head = worldbody.find(".//body[@name='head_pitch_link']")
        if spec.robot_name != "x2" or head is None or not 0 < head_guard_radius < .2:
            raise ValueError("Expected a valid X2 head guard")
        ET.SubElement(head, "geom", name="nav_head_guard", type="sphere", group="5",
                      size=str(head_guard_radius), rgba="0 0 0 0", contype="2", conaffinity="0")

    # Add ground plane (contype=2, conaffinity=3 so raycasts & robot feet both hit it cleanly)
    ET.SubElement(
        worldbody,
        "geom",
        attrib={
            "name": "ground_floor",
            "type": "plane",
            # MuJoCo rays clip to the visible plane. Leave room beyond long routes.
            "size": f"{max(20., abs(scen.goal_xy[0]) + 7.)} {max(20., abs(scen.goal_xy[1]) + 7.)} 0.1",
            "pos": "0 0 0",
            "contype": "1",
            "conaffinity": "1",
            "friction": "1.0 0.005 0.0001",
            "rgba": "0.86 0.88 0.90 1",
        },
    )

    # Add static 3D obstacle boxes (group=0 so `mj_multiRay` with geomgroup=[1,0,0,0,0,0] detects only world/obstacles!)
    for box in scen.obstacles:
        cx, cy, cz = box.center_xyz
        hx, hy, hz = box.half_extents_xyz
        r, g, b, a = box.rgba
        ET.SubElement(
            worldbody,
            "geom",
            attrib={
                "name": f"obs_{box.name}",
                "type": "box",
                "pos": f"{cx:.4f} {cy:.4f} {cz:.4f}",
                "size": f"{hx:.4f} {hy:.4f} {hz:.4f}",
                "group": "0",
                "contype": "1",
                "conaffinity": "3" if head_guard_radius is not None else "1",
                "rgba": f"{r:.3f} {g:.3f} {b:.3f} {a:.3f}",
            },
        )

    # Put all robot geoms in geom group >= 1 so egocentric LiDAR/RayCaster never hits the robot's own limbs
    for body in worldbody.findall("body"):
        for g_el in body.iter("geom"):
            if g_el.attrib.get("group", "0") == "0":
                g_el.set("group", "1")

    # Visual-only green goal marker mocap body
    gx, gy = scen.goal_xy
    goal_body = ET.SubElement(
        worldbody,
        "body",
        attrib={"name": "nav_goal_marker", "mocap": "true", "pos": f"{gx:.3f} {gy:.3f} 0.50"},
    )
    ET.SubElement(
        goal_body,
        "geom",
        attrib={
            "name": "goal_sphere",
            "type": "sphere",
            "size": "0.14",
            "group": "4",
            "contype": "0",
            "conaffinity": "0",
            "rgba": "0.15 0.88 0.32 0.65",
        },
    )

    xml_str = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)
    reset_robot_in_mujoco(model, data, spec, start_xy=scen.start_xy, yaw=0.0)
    return model, data, scen


def get_mujoco_joint_bindings(
    model: mujoco.MjModel,
    joint_names: tuple[str, ...] | list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(qpos_adrs, qvel_adrs, ctrl_idxs)` mapped strictly by joint name (eliminating X2 head-motor order bugs)."""
    qpos_adrs = np.zeros(len(joint_names), dtype=np.int64)
    qvel_adrs = np.zeros(len(joint_names), dtype=np.int64)
    ctrl_idxs = np.full(len(joint_names), -1, dtype=np.int64)

    jnt_to_act: dict[int, int] = {}
    for act_id in range(model.nu):
        trn_jnt = int(model.actuator_trnid[act_id, 0])
        jnt_to_act[trn_jnt] = act_id

    for i, jn in enumerate(joint_names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
            raise KeyError(f"Joint '{jn}' not found in MuJoCo model.")
        qpos_adrs[i] = int(model.jnt_qposadr[jid])
        qvel_adrs[i] = int(model.jnt_dofadr[jid])
        if jid not in jnt_to_act:
            raise KeyError(f"Actuator for joint '{jn}' not found in MuJoCo model.")
        ctrl_idxs[i] = jnt_to_act[jid]

    return qpos_adrs, qvel_adrs, ctrl_idxs


def reset_robot_in_mujoco(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: EmbodimentSpec,
    start_xy: tuple[float, float] = (0.0, 0.0),
    yaw: float = 0.0,
) -> None:
    """Initialize robot root pose & canonical 29-DoF default standing configuration cleanly on the floor."""
    mujoco.mj_resetData(model, data)
    data.qpos[0] = start_xy[0]
    data.qpos[1] = start_xy[1]
    data.qpos[2] = spec.nominal_pelvis_z
    data.qpos[3] = np.cos(0.5 * yaw)
    data.qpos[4] = 0.0
    data.qpos[5] = 0.0
    data.qpos[6] = np.sin(0.5 * yaw)

    qpos_adrs, _, _ = get_mujoco_joint_bindings(model, spec.canonical_joint_names)
    data.qpos[qpos_adrs] = spec.default_joint_pos_29
    for extra_jn in spec.extra_locked_joints:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, extra_jn)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = 0.0

    mujoco.mj_forward(model, data)
