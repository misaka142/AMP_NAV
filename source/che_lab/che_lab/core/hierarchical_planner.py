"""10Hz Hierarchical Local Obstacle-Avoidance & Multi-Posture Primitive Planner.

Supports both:
- Phase 1 (`enable_multiposture=False`): 3D upright velocity command `(vx, vy, wz)` for point-to-point
  planar obstacle avoidance around pillars and walls (Acceptance Criterion 1).
- Phase 2A (`enable_multiposture=True`): 5D Smart Motion Primitive `(vx, vy, wz, target_pelvis_z, posture_id)`
  using the 3D multi-layer ray sensor to automatically switch between:
  * `POSTURE_UPRIGHT (0)`: smooth forward walking & turning around pillars,
  * `POSTURE_CROUCH (1)`: lowering pelvis height when a suspended overhang (`ceiling < standing_head_z - 0.04`) is ahead,
  * `POSTURE_SIDESTEP (2)`: rotating body yaw 90 degrees FIRST, keeping visual leg/torso profile strictly centered
    between doorway walls (including single-wall blind-spot feedback after rotating 90 deg), and only returning to
    upright after the body has completely cleared the narrow doorway!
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
        max_vx: float = 0.68,
        max_vy: float = 0.42,
        max_wz: float = 0.90,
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
        # Compensates front-heavy visual envelope (toes/knees extend further forward than heels when facing -Y wall)
        self._sidestep_center_bias: float = 0.028 if spec.robot_name == "g1" else 0.002
        self._crouch_hold_steps: int = 0
        self._sidestep_hold_steps: int = 0
        self._recover_heading: bool = False
        self._cached_gap_half: float = 0.22
        self._prev_wz: float = 0.0

    def reset(self) -> None:
        self._crouch_hold_steps = 0
        self._sidestep_hold_steps = 0
        self._recover_heading = False
        self._cached_gap_half = 0.22
        self._prev_wz = 0.0

    def _smooth_wz(self, raw_wz: float) -> float:
        clamped = float(np.clip(raw_wz, -self.max_wz, self.max_wz))
        # Gentle rate limiter prevents abrupt steering whips that twist bipedal hips
        max_step = 0.45
        wz = self._prev_wz + float(np.clip(clamped - self._prev_wz, -max_step, max_step))
        self._prev_wz = wz
        return wz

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
            self._prev_wz = 0.0
            return NavigationCommand5D(0.0, 0.0, 0.0, self.spec.nominal_pelvis_z, POSTURE_UPRIGHT, goal_dist, True)

        yaw = quat_wxyz_to_yaw_np(pelvis_quat_wxyz)
        goal_yaw_w = math.atan2(dy_w, dx_w)
        heading_err = wrap_to_pi(goal_yaw_w - yaw)

        sensor_z_w = rz + float(self.spec.sensor_offset_torso[2])
        clearance = analyze_corridor_clearance_np(raw_ray_dists, sensor_z_w, self.ray_cfg)

        # Express obstacle hit points relative to PELVIS center in world XY
        cy, sy = math.cos(yaw), math.sin(yaw)
        hit_mask = raw_ray_dists < (self.ray_cfg.max_range - 1e-3)
        pts_local = self._local_dirs[hit_mask] * raw_ray_dists[hit_mask, None]
        fwd_off = float(self.spec.sensor_offset_torso[0])
        pts_world_xy_rel = np.zeros((pts_local.shape[0], 2), dtype=np.float32)
        if pts_local.shape[0] > 0:
            lx = pts_local[:, 0] + fwd_off
            ly = pts_local[:, 1]
            pts_world_xy_rel[:, 0] = cy * lx - sy * ly
            pts_world_xy_rel[:, 1] = sy * lx + cy * ly
        pts_z_w = pts_local[:, 2] + sensor_z_w if pts_local.shape[0] > 0 else np.empty((0,), dtype=np.float32)

        # Project hits into goal-heading frame (g_fwd, g_lat) so doorway geometry stays invariant while turned 90 deg
        cg, sg = math.cos(goal_yaw_w), math.sin(goal_yaw_w)
        g_fwd = cg * pts_world_xy_rel[:, 0] + sg * pts_world_xy_rel[:, 1]
        g_lat = -sg * pts_world_xy_rel[:, 0] + cg * pts_world_xy_rel[:, 1]

        gap_in_goal_dir = 2.0
        gap_lat_offset = 0.0
        overhang_in_goal_dir = 2.0
        low_center_goal_blocked = False
        wall_visible_in_door = False
        min_right_wall_dist = 2.0

        crouch_thresh = self.spec.standing_head_z - 0.04
        narrow_upper = self.spec.standing_width + 0.08
        narrow_lower = self.spec.sideways_width + 0.04

        if pts_local.shape[0] > 0:
            # Only trigger NEW doorway entry for walls strictly AHEAD (`g_fwd > +0.05`) so exited doorways never re-trigger!
            low_goal = (g_fwd > 0.05) & (g_fwd < 0.78) & (pts_z_w > 0.08) & (pts_z_w < 0.76)
            if np.any(low_goal):
                gl = g_lat[low_goal]
                if np.any(np.abs(gl) < 0.14):
                    low_center_goal_blocked = True
                else:
                    lw = gl[(gl > 0.10) & (gl < 0.75)]
                    rw = gl[(gl < -0.10) & (gl > -0.75)]
                    if lw.size > 0 and rw.size > 0:
                        yl, yr = float(np.min(lw)), float(np.max(rw))
                        gap_in_goal_dir = max(0.0, yl - yr)
                        gap_lat_offset = 0.5 * (yl + yr)
                        if narrow_lower <= gap_in_goal_dir <= narrow_upper:
                            self._cached_gap_half = 0.5 * gap_in_goal_dir

            # When already sidestepping (facing -Y right wall, so +Y left wall is in rear sensor blind spot!),
            # reconstruct exact doorway center from the visible front wall & cached gap half-width!
            if self._sidestep_hold_steps > 0:
                near_door = (g_fwd > -0.28) & (g_fwd < 0.72) & (pts_z_w > 0.08) & (pts_z_w < 1.15)
                if np.any(near_door):
                    gl_n = g_lat[near_door]
                    lw_n = gl_n[(gl_n > 0.08) & (gl_n < 0.65)]
                    rw_n = gl_n[(gl_n < -0.08) & (gl_n > -0.65)]
                    if lw_n.size > 0 and rw_n.size > 0:
                        gap_lat_offset = 0.5 * (float(np.min(lw_n)) + float(np.max(rw_n)))
                        min_right_wall_dist = abs(float(np.max(rw_n)))
                    elif rw_n.size > 0:
                        yr_n = float(np.max(rw_n))
                        gap_lat_offset = yr_n + self._cached_gap_half
                        min_right_wall_dist = abs(yr_n)
                    elif lw_n.size > 0:
                        yl_n = float(np.min(lw_n))
                        gap_lat_offset = yl_n - self._cached_gap_half

                # Keep sidestep locked while ANY doorway wall remains alongside the legs/torso/wrists!
                alongside = (g_fwd > -0.26) & (g_fwd < 0.42) & (np.abs(g_lat) < 0.50) & (pts_z_w > 0.08) & (pts_z_w < 1.15)
                if np.any(alongside):
                    wall_visible_in_door = True

            # True suspended overhangs have ZERO floor-standing obstacles across the corridor width |g_lat| < 0.55m!
            low_any_ahead = (g_fwd > -0.25) & (g_fwd < 1.25) & (np.abs(g_lat) < 0.55) & (pts_z_w > 0.08) & (pts_z_w < 0.76)
            hi_goal = (g_fwd > -0.25) & (g_fwd < 0.85) & (np.abs(g_lat) < 0.16) & (pts_z_w >= 0.82) & (pts_z_w <= 1.25)
            if np.any(hi_goal) and (not np.any(low_any_ahead)):
                overhang_in_goal_dir = float(np.min(pts_z_w[hi_goal]))

        min_ceil = overhang_in_goal_dir
        eff_gap = gap_in_goal_dir

        if (
            self.enable_multiposture
            and self._sidestep_hold_steps == 0
            and abs(heading_err) < 0.45
            and min_ceil < crouch_thresh
            and not low_center_goal_blocked
        ):
            self._crouch_hold_steps = 18
        elif self._crouch_hold_steps > 0:
            self._crouch_hold_steps -= 1

        if self.enable_multiposture and self._crouch_hold_steps == 0 and (narrow_lower <= eff_gap <= narrow_upper):
            if self._sidestep_hold_steps == 0:
                # Initial entry hold gives time to complete 90-deg turn before entering the doorway
                self._sidestep_hold_steps = 12
            elif wall_visible_in_door:
                self._sidestep_hold_steps = 5
        elif self._sidestep_hold_steps > 0:
            if wall_visible_in_door:
                # Never drop out of sidestep while physically inside or immediately exiting the doorway
                self._sidestep_hold_steps = 5
            else:
                self._sidestep_hold_steps -= 1
                if self._sidestep_hold_steps == 0:
                    # Cleanly pivot back to forward heading once out of the doorway (hysteresis prevents chattering!)
                    self._recover_heading = True

        # Priority 1: Crouch walk under suspended overhang lintel
        if self._crouch_hold_steps > 0:
            head_to_pelvis = self.spec.standing_head_z - self.spec.nominal_pelvis_z
            safe_pelvis = float(
                np.clip(min_ceil - head_to_pelvis - 0.07, self.spec.crouch_pelvis_z, self.spec.nominal_pelvis_z - 0.14)
            )
            if min_ceil >= crouch_thresh:
                safe_pelvis = self.spec.crouch_pelvis_z + 0.02
            wz = self._smooth_wz(1.6 * heading_err)
            vx = float(np.clip(0.42 * math.cos(heading_err), 0.20, 0.42))
            vy = float(np.clip(0.28 * math.sin(heading_err), -0.15, 0.15))
            return NavigationCommand5D(vx, vy, wz, safe_pelvis, POSTURE_CROUCH, goal_dist, False)

        # Priority 2: Sidestep through narrow gap (rotate FIRST, center visual envelope, advance cleanly!)
        if self._sidestep_hold_steps > 0:
            desired_yaw = wrap_to_pi(goal_yaw_w - 0.5 * math.pi)
            yaw_err_side = wrap_to_pi(desired_yaw - yaw)
            wz = self._smooth_wz(2.2 * yaw_err_side)

            # Target slightly toward +Y (away from -Y wall) so front-protruding toes/knees sit dead-center in the gap
            lat_err = gap_lat_offset + self._sidestep_center_bias
            v_goal_lat = float(np.clip(2.4 * lat_err, -0.24, 0.24))

            if abs(yaw_err_side) > 0.14:
                # Finish rotating 90 deg BEFORE entering the narrow doorway (prevents diagonal leg clipping!)
                v_goal_fwd = 0.0
            elif abs(lat_err) > 0.045 or min_right_wall_dist < 0.185:
                # Re-center first if close to either wall
                v_goal_fwd = 0.08
            else:
                v_goal_fwd = 0.40

            # Rotate vector from goal frame (`goal_yaw_w`) into body frame (`yaw`): angle delta = `heading_err`
            ch, sh = math.cos(heading_err), math.sin(heading_err)
            vx = float(np.clip(v_goal_fwd * ch - v_goal_lat * sh, -self.max_vx, self.max_vx))
            vy = float(np.clip(v_goal_fwd * sh + v_goal_lat * ch, -self.max_vy, self.max_vy))
            return NavigationCommand5D(vx, vy, wz, self.spec.nominal_pelvis_z, POSTURE_SIDESTEP, goal_dist, False)

        # Priority 3: Upright obstacle avoidance
        # Hysteresis post-sidestep pivot: rotate cleanly all the way back to forward (< 14 deg) without oscillation,
        # then NEVER interrupt smooth curved steering around pillars!
        if self._recover_heading:
            if abs(heading_err) < 0.24:
                self._recover_heading = False
            else:
                wz = self._smooth_wz(2.2 * heading_err)
                return NavigationCommand5D(0.0, 0.0, wz, self.spec.nominal_pelvis_z, POSTURE_UPRIGHT, goal_dist, False)

        att_x = math.cos(heading_err)
        att_y = math.sin(heading_err)
        rep_x, rep_y = 0.0, 0.0

        if pts_local.shape[0] > 0:
            # Focus repulsion on obstacles genuinely inside our corridor lane (`|ly| < 0.72m`) so distant outer walls
            # never fight pillar avoidance and cause S-wiggle!
            low_obs = (pts_z_w > 0.08) & (pts_z_w < 1.15) & (pts_local[:, 0] > -0.10) & (np.abs(pts_local[:, 1]) < 0.72)
            obs_pts = pts_local[low_obs, :2]
            if obs_pts.shape[0] > 0:
                dists = np.linalg.norm(obs_pts, axis=1)
                influence = 1.35
                close = (dists > 0.08) & (dists < influence)
                if np.any(close):
                    cp = obs_pts[close]
                    cd = dists[close]
                    weights = ((1.0 / cd) - (1.0 / influence)) / (cd * cd)
                    rep_vec = -np.sum((cp / cd[:, None]) * weights[:, None], axis=0) / max(cp.shape[0], 1)
                    rep_x = float(np.clip(rep_vec[0], -0.8, 0.8))
                    rep_y = float(np.clip(rep_vec[1], -2.8, 2.8))
                    if clearance.front_blocked_dist < 1.60:
                        mean_obs_y = float(np.mean(cp[:, 1]))
                        rep_y += -1.75 if mean_obs_y >= -0.05 else 1.75

        des_dir_x = att_x + 0.55 * rep_x
        des_dir_y = att_y + 1.65 * rep_y
        steer_angle = math.atan2(des_dir_y, des_dir_x)

        speed_scale = min(1.0, goal_dist / 0.8)
        # Smooth cornering: maintain fluid forward stride along wide arc around pillars (zero oscillation!)
        turn_slowdown = max(0.62, math.cos(steer_angle))
        vx = float(np.clip(self.max_vx * speed_scale * turn_slowdown, 0.32, self.max_vx))
        vy = float(np.clip(0.35 * self.max_vy * math.sin(steer_angle), -self.max_vy, self.max_vy))
        wz = self._smooth_wz(1.75 * steer_angle)

        return NavigationCommand5D(vx, vy, wz, self.spec.nominal_pelvis_z, POSTURE_UPRIGHT, goal_dist, False)
