"""10Hz Hierarchical Local Obstacle-Avoidance & Multi-Posture Primitive Planner.

Supports both:
- Phase 1 (`enable_multiposture=False`): 3D upright velocity command `(vx, vy, wz)` for point-to-point
  planar obstacle avoidance around pillars and walls (Acceptance Criterion 1).
- Phase 2A (`enable_multiposture=True`): 5D Smart Motion Primitive `(vx, vy, wz, target_pelvis_z, posture_id)`
  using the 3D multi-layer ray sensor to automatically switch between:
  * `POSTURE_UPRIGHT (0)`: normal fast forward walking & steering around pillars,
  * `POSTURE_CROUCH (1)`: lowering pelvis height when a suspended overhang (`ceiling < standing_head_z - 0.04`) is ahead,
  * `POSTURE_SIDESTEP (2)`: rotating body yaw 90 degrees to align thin chest profile with narrow doorway
    (`sideways_width + 0.06 <= gap_width <= standing_width + 0.06`) and crab-walking laterally (`vy`) through it!
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .embodiment import (
    POSTURE_CROUCH,
    POSTURE_SIDESTEP,
    POSTURE_UPRIGHT,
    EmbodimentSpec,
)
from .perception import (
    DEFAULT_RAY_CFG,
    MultiLayerRayCfg,
    analyze_corridor_clearance_np,
    build_local_ray_directions_np,
    quat_wxyz_to_yaw_np,
)


def wrap_to_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass(frozen=True)
class NavigationCommand5D:
    """5D whole-body locomotion primitive output by the 10Hz planner."""

    vx: float
    vy: float
    wz: float
    target_pelvis_z: float
    posture_id: int
    goal_dist: float
    reached_goal: bool

    def as_array_3d(self) -> np.ndarray:
        return np.array([self.vx, self.vy, self.wz], dtype=np.float32)

    def as_array_5d(self) -> np.ndarray:
        return np.array(
            [self.vx, self.vy, self.wz, self.target_pelvis_z, float(self.posture_id)],
            dtype=np.float32,
        )


class HierarchicalNavigationPlanner:
    """Lightweight 10Hz geometric potential-field + 3D posture-morphing local planner."""

    def __init__(
        self,
        spec: EmbodimentSpec,
        enable_multiposture: bool = True,
        max_vx: float = 0.75,
        max_vy: float = 0.42,
        max_wz: float = 1.10,
        goal_tolerance: float = 0.28,
        ray_cfg: MultiLayerRayCfg = DEFAULT_RAY_CFG,
    ) -> None:
        self.spec = spec
        self.enable_multiposture = enable_multiposture
        self.max_vx = max_vx
        self.max_vy = max_vy
        self.max_wz = max_wz
        self.goal_tolerance = goal_tolerance
        self.ray_cfg = ray_cfg
        self._local_dirs = build_local_ray_directions_np(ray_cfg)
        self._crouch_hold_steps = 0
        self._sidestep_hold_steps = 0

    def reset(self) -> None:
        self._crouch_hold_steps = 0
        self._sidestep_hold_steps = 0

    def compute_command(
        self,
        pelvis_pos_w: np.ndarray,
        pelvis_quat_wxyz: np.ndarray,
        goal_xy_w: tuple[float, float] | np.ndarray,
        raw_ray_dists: np.ndarray,
    ) -> NavigationCommand5D:
        """Compute 5D locomotion command at 10Hz given current pose, goal XY, and 105-ray distances."""
        rx, ry, rz = float(pelvis_pos_w[0]), float(pelvis_pos_w[1]), float(pelvis_pos_w[2])
        gx, gy = float(goal_xy_w[0]), float(goal_xy_w[1])
        dx_w, dy_w = gx - rx, gy - ry
        goal_dist = math.hypot(dx_w, dy_w)

        if goal_dist <= self.goal_tolerance:
            return NavigationCommand5D(0.0, 0.0, 0.0, self.spec.nominal_pelvis_z, POSTURE_UPRIGHT, goal_dist, True)

        yaw = quat_wxyz_to_yaw_np(pelvis_quat_wxyz)
        goal_yaw_w = math.atan2(dy_w, dx_w)
        heading_err = wrap_to_pi(goal_yaw_w - yaw)

        sensor_z_w = rz + float(self.spec.sensor_offset_torso[2])
        clearance = analyze_corridor_clearance_np(raw_ray_dists, sensor_z_w, self.ray_cfg)

        # Also inspect rays rotated toward the goal direction when the robot is already turned 90 deg for sidestepping!
        cy, sy = math.cos(yaw), math.sin(yaw)
        hit_mask = raw_ray_dists < (self.ray_cfg.max_range - 1e-3)
        pts_local = self._local_dirs[hit_mask] * raw_ray_dists[hit_mask, None]
        # Express obstacle hit points relative to PELVIS center (accounting for sensor_forward_offset!)
        fwd_off = float(self.spec.sensor_offset_torso[0])
        pts_world_xy_rel = np.zeros((pts_local.shape[0], 2), dtype=np.float32)
        if pts_local.shape[0] > 0:
            lx = pts_local[:, 0] + fwd_off
            ly = pts_local[:, 1]
            pts_world_xy_rel[:, 0] = cy * lx - sy * ly
            pts_world_xy_rel[:, 1] = sy * lx + cy * ly
        pts_z_w = pts_local[:, 2] + sensor_z_w if pts_local.shape[0] > 0 else np.empty((0,), dtype=np.float32)

        # Project obstacle hits into goal-heading frame (g_fwd, g_lat) so narrow-gap detection stays stable while turned 90 deg!
        cg, sg = math.cos(goal_yaw_w), math.sin(goal_yaw_w)
        g_fwd = cg * pts_world_xy_rel[:, 0] + sg * pts_world_xy_rel[:, 1]
        g_lat = -sg * pts_world_xy_rel[:, 0] + cg * pts_world_xy_rel[:, 1]

        gap_in_goal_dir = 2.0
        gap_lat_offset = 0.0
        overhang_in_goal_dir = 2.0
        low_center_goal_blocked = False
        if pts_local.shape[0] > 0:
            low_goal = (g_fwd > -0.25) & (g_fwd < 0.95) & (pts_z_w > 0.08) & (pts_z_w < 0.76)
            if np.any(low_goal):
                gl = g_lat[low_goal]
                if np.any(np.abs(gl) < 0.16):
                    low_center_goal_blocked = True
                else:
                    lw = gl[(gl > 0.10) & (gl < 0.75)]
                    rw = gl[(gl < -0.10) & (gl > -0.75)]
                    if lw.size > 0 and rw.size > 0:
                        yl, yr = float(np.min(lw)), float(np.max(rw))
                        gap_in_goal_dir = max(0.0, yl - yr)
                        gap_lat_offset = 0.5 * (yl + yr)

            # True suspended overhangs have ZERO floor-standing obstacles across the corridor width |g_lat| < 0.55m!
            low_any_ahead = (g_fwd > -0.25) & (g_fwd < 1.45) & (np.abs(g_lat) < 0.55) & (pts_z_w > 0.08) & (pts_z_w < 0.76)
            hi_goal = (g_fwd > -0.25) & (g_fwd < 1.15) & (np.abs(g_lat) < 0.16) & (pts_z_w >= 0.82) & (pts_z_w <= 1.25)
            if np.any(hi_goal) and (not np.any(low_any_ahead)):
                overhang_in_goal_dir = float(np.min(pts_z_w[hi_goal]))

        min_ceil = overhang_in_goal_dir
        eff_gap = gap_in_goal_dir

        crouch_thresh = self.spec.standing_head_z - 0.04
        narrow_upper = self.spec.standing_width + 0.08
        narrow_lower = self.spec.sideways_width + 0.04

        if (
            self.enable_multiposture
            and self._sidestep_hold_steps == 0
            and abs(heading_err) < 0.45
            and min_ceil < crouch_thresh
            and not low_center_goal_blocked
        ):
            self._crouch_hold_steps = 23
        elif self._crouch_hold_steps > 0:
            self._crouch_hold_steps -= 1

        if self.enable_multiposture and self._crouch_hold_steps == 0 and (narrow_lower <= eff_gap <= narrow_upper):
            self._sidestep_hold_steps = 27
        elif self._sidestep_hold_steps > 0:
            self._sidestep_hold_steps -= 1

        # Priority 1: Crouch walk under suspended overhang lintel
        if self._crouch_hold_steps > 0:
            head_to_pelvis = self.spec.standing_head_z - self.spec.nominal_pelvis_z
            safe_pelvis = float(
                np.clip(min_ceil - head_to_pelvis - 0.07, self.spec.crouch_pelvis_z, self.spec.nominal_pelvis_z - 0.14)
            )
            if min_ceil >= crouch_thresh:
                safe_pelvis = self.spec.crouch_pelvis_z + 0.02
            wz = float(np.clip(1.8 * heading_err, -0.85, 0.85))
            vx = float(np.clip(0.48 * math.cos(heading_err), 0.20, 0.50))
            vy = float(np.clip(0.35 * math.sin(heading_err), -0.18, 0.18))
            return NavigationCommand5D(vx, vy, wz, safe_pelvis, POSTURE_CROUCH, goal_dist, False)

        # Priority 2: Sidestep through narrow gap
        # Plan `(v_goal_fwd, v_goal_lat)` in goal frame and rotate cleanly into current body frame `(vx, vy)`!
        if self._sidestep_hold_steps > 0:
            desired_yaw = wrap_to_pi(goal_yaw_w - 0.5 * math.pi)
            yaw_err_side = wrap_to_pi(desired_yaw - yaw)
            wz = float(np.clip(2.6 * yaw_err_side, -self.max_wz, self.max_wz))

            v_goal_fwd = 0.12 if abs(yaw_err_side) > 0.25 else 0.36
            v_goal_lat = float(np.clip(1.5 * gap_lat_offset, -0.22, 0.22))
            # Rotate vector from goal frame (`goal_yaw_w`) into body frame (`yaw`): angle delta = `heading_err`
            ch, sh = math.cos(heading_err), math.sin(heading_err)
            vx = float(np.clip(v_goal_fwd * ch - v_goal_lat * sh, -self.max_vx, self.max_vx))
            vy = float(np.clip(v_goal_fwd * sh + v_goal_lat * ch, -self.max_vy, self.max_vy))
            return NavigationCommand5D(vx, vy, wz, self.spec.nominal_pelvis_z, POSTURE_SIDESTEP, goal_dist, False)

        # Priority 3: Upright obstacle avoidance (align yaw first if recovering from 90-deg sidestep)
        if abs(heading_err) > 0.55:
            wz = float(np.clip(2.4 * heading_err, -self.max_wz, self.max_wz))
            return NavigationCommand5D(0.04, 0.0, wz, self.spec.nominal_pelvis_z, POSTURE_UPRIGHT, goal_dist, False)

        att_x = math.cos(heading_err)
        att_y = math.sin(heading_err)
        rep_x, rep_y = 0.0, 0.0

        if pts_local.shape[0] > 0:
            low_obs = (pts_z_w > 0.08) & (pts_z_w < 1.15) & (pts_local[:, 0] > -0.10) & (np.abs(pts_local[:, 1]) < 1.10)
            obs_pts = pts_local[low_obs, :2]
            if obs_pts.shape[0] > 0:
                dists = np.linalg.norm(obs_pts, axis=1)
                influence = 1.55
                close = (dists > 0.08) & (dists < influence)
                if np.any(close):
                    cp = obs_pts[close]
                    cd = dists[close]
                    weights = ((1.0 / cd) - (1.0 / influence)) / (cd * cd)
                    rep_vec = -np.sum((cp / cd[:, None]) * weights[:, None], axis=0) / max(cp.shape[0], 1)
                    rep_x = float(np.clip(rep_vec[0], -1.2, 0.8))
                    rep_y = float(np.clip(rep_vec[1], -2.5, 2.5))
                    if clearance.front_blocked_dist < 1.60:
                        mean_obs_y = float(np.mean(cp[:, 1]))
                        rep_y += -1.80 if mean_obs_y >= -0.05 else 1.80

        des_dir_x = att_x + 0.85 * rep_x
        des_dir_y = att_y + 1.55 * rep_y
        steer_angle = math.atan2(des_dir_y, des_dir_x)

        speed_scale = min(1.0, goal_dist / 0.8)
        vx = float(np.clip(self.max_vx * speed_scale * max(0.15, math.cos(steer_angle)), 0.10, self.max_vx))
        vy = float(np.clip(0.45 * self.max_vy * math.sin(steer_angle), -self.max_vy, self.max_vy))
        wz = float(np.clip(1.9 * steer_angle, -self.max_wz, self.max_wz))

        return NavigationCommand5D(vx, vy, wz, self.spec.nominal_pelvis_z, POSTURE_UPRIGHT, goal_dist, False)
