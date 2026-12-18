"""10Hz Egocentric Online-Mapping & Physically-Feasible Multi-Posture Navigation Planner.

Upgrades the CHE local planner from a pure reactive potential field (which deadlocks behind solid walls or U-traps)
into a mapless, purely onboard 105-ray 2.5D traversability mapper + multi-posture A* + manifold-aligned controller:
- Accepts either world goals `goal_xy_w` OR robot-centric relative goals `(dx_body, dy_body)` via
  `egocentric_goal_to_world(...)` / `set_relative_goal_body(...)`.
- Zero prior map cheating: builds its 2.5D obstacle & overhang representation strictly online from the 105 3D rays.
- Physically feasible humanoid trajectories:
  * Upright wide-clearance paths with bounded-curvature pure-pursuit carrot steering (smooth turning gaits),
  * Pre-doorway upright staging -> 90-deg in-place alignment -> blind-spot-compensated centered crab walk for ANY
    off-axis or arbitrarily oriented narrow doorway,
  * Pre-beam smooth crouch ducking aligned with the local A* corridor tangent (works for off-axis overhang tunnels).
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
from .nav_grid_planner import (
    CELL_CROUCH,
    CELL_SIDESTEP,
    DoorwayTransitLock,
    Online25DTraversabilityMap,
)
from .perception import (
    DEFAULT_RAY_CFG,
    MultiLayerRayCfg,
    build_local_ray_directions_np,
    quat_wxyz_to_yaw_np,
)


def wrap_to_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def egocentric_goal_to_world(
    pelvis_pos_w: np.ndarray,
    pelvis_quat_wxyz: np.ndarray,
    rel_goal_body_xy: tuple[float, float] | np.ndarray,
) -> tuple[float, float]:
    """Convert a goal specified in the robot's current body frame `(+X forward, +Y left)` into world/odom XY."""
    yaw = quat_wxyz_to_yaw_np(pelvis_quat_wxyz)
    cy, sy = math.cos(yaw), math.sin(yaw)
    dx_b, dy_b = float(rel_goal_body_xy[0]), float(rel_goal_body_xy[1])
    gx = float(pelvis_pos_w[0]) + cy * dx_b - sy * dy_b
    gy = float(pelvis_pos_w[1]) + sy * dx_b + cy * dy_b
    return (gx, gy)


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
    """10Hz mapless 2.5D A* + manifold-aligned multi-posture local/global navigation planner."""

    def __init__(
        self,
        spec: EmbodimentSpec,
        enable_multiposture: bool = True,
        max_vx: float = 0.68,
        max_vy: float = 0.42,
        max_wz: float = 0.90,
        goal_tolerance: float = 0.28,
        ray_cfg: MultiLayerRayCfg = DEFAULT_RAY_CFG,
        map_x_bounds: tuple[float, float] = (-1.1, 7.8),
        map_y_bounds: tuple[float, float] = (-2.45, 2.45),
    ) -> None:
        self.spec = spec
        self.enable_multiposture = enable_multiposture
        self.max_vx = max_vx
        self.max_vy = max_vy
        self.max_wz = max_wz
        self.goal_tolerance = goal_tolerance
        self.ray_cfg = ray_cfg
        self._local_dirs = build_local_ray_directions_np(ray_cfg)
        self._sidestep_center_bias: float = 0.028 if spec.robot_name == "g1" else 0.002

        self.grid_map = Online25DTraversabilityMap(
            spec,
            x_bounds=map_x_bounds,
            y_bounds=map_y_bounds,
            resolution=0.05,
            ray_cfg=ray_cfg,
        )

        self.planned_path_xy: np.ndarray = np.zeros((0, 2), dtype=np.float64)
        self.planned_modes: np.ndarray = np.zeros((0,), dtype=np.uint8)
        self._anchored_goal_xy: tuple[float, float] | None = None
        self._tick: int = 0
        self._crouch_hold_steps: int = 0
        self._door_lock: DoorwayTransitLock | None = None
        self._recover_heading: bool = False
        self._prev_wz: float = 0.0

    def reset(self) -> None:
        self.grid_map.reset()
        self.planned_path_xy = np.zeros((0, 2), dtype=np.float64)
        self.planned_modes = np.zeros((0,), dtype=np.uint8)
        self._anchored_goal_xy = None
        self._tick = 0
        self._crouch_hold_steps = 0
        self._door_lock = None
        self._recover_heading = False
        self._prev_wz = 0.0

    def set_relative_goal_body(
        self,
        pelvis_pos_w: np.ndarray,
        pelvis_quat_wxyz: np.ndarray,
        rel_goal_body_xy: tuple[float, float] | np.ndarray,
    ) -> tuple[float, float]:
        """Anchor a robot-centric relative target `(dx_body, dy_body)` into the odom/world frame."""
        self._anchored_goal_xy = egocentric_goal_to_world(pelvis_pos_w, pelvis_quat_wxyz, rel_goal_body_xy)
        return self._anchored_goal_xy

    def get_debug_path(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(planned_path_xy (K, 2), planned_modes (K,))` for 3D viewer visualization & feasibility checks."""
        return self.planned_path_xy, self.planned_modes

    def _smooth_wz(self, raw_wz: float) -> float:
        clamped = float(np.clip(raw_wz, -self.max_wz, self.max_wz))
        max_step = 0.45
        wz = self._prev_wz + float(np.clip(clamped - self._prev_wz, -max_step, max_step))
        self._prev_wz = wz
        return wz

    def _path_needs_replan(self, cur_xy: np.ndarray, goal_xy: np.ndarray) -> bool:
        if self.planned_path_xy.shape[0] == 0:
            return True
        if float(np.linalg.norm(self.planned_path_xy[-1] - goal_xy)) > 0.12:
            return True
        if self._tick % 2 == 0:
            return True
        # Immediate replan if any upcoming cell on current path became newly blocked
        for pt in self.planned_path_xy[:12]:
            ix, iy = self.grid_map.world_to_grid(float(pt[0]), float(pt[1]))
            if self.grid_map.cell_mode[ix, iy] == 3:
                return True
        _ = cur_xy
        return False

    def _select_carrot_along_path(self, cur_xy: np.ndarray, lookahead_m: float = 0.56) -> tuple[np.ndarray, int, np.ndarray]:
        """Find nearest path vertex and return `(carrot_xy, nearest_idx, local_path_tangent)`."""
        pts = self.planned_path_xy
        if pts.shape[0] == 1:
            vec = pts[0] - cur_xy
            nrm = max(float(np.linalg.norm(vec)), 1e-6)
            return pts[0], 0, vec / nrm

        dists = np.linalg.norm(pts - cur_xy[None, :], axis=1)
        i_near = int(np.argmin(dists))
        acc = 0.0
        carrot = pts[-1]
        for idx in range(i_near, len(pts) - 1):
            seg = pts[idx + 1] - pts[idx]
            seg_len = float(np.linalg.norm(seg))
            if acc + seg_len >= lookahead_m:
                rem = lookahead_m - acc
                u = float(np.clip(rem / max(seg_len, 1e-6), 0.0, 1.0))
                carrot = (1.0 - u) * pts[idx] + u * pts[idx + 1]
                break
            acc += seg_len

        tan_vec = carrot - cur_xy
        tn = float(np.linalg.norm(tan_vec))
        if tn < 1e-5:
            tan_vec = pts[-1] - cur_xy
            tn = max(float(np.linalg.norm(tan_vec)), 1e-6)
        return carrot, i_near, tan_vec / tn

    def _detect_upcoming_doorway_on_path(
        self,
        cur_xy: np.ndarray,
        i_near: int,
        pts_world_xy_rel: np.ndarray,
        pts_z_w: np.ndarray,
    ) -> DoorwayTransitLock | None:
        """Check if the planned feasible path threads a genuine two-walled narrow doorway within 1.25m ahead."""
        pts = self.planned_path_xy
        modes = self.planned_modes
        acc = 0.0
        side_indices: list[int] = []
        for idx in range(i_near, len(pts)):
            if idx > i_near:
                acc += float(np.linalg.norm(pts[idx] - pts[idx - 1]))
            if acc > 1.25 and not side_indices:
                break
            if acc > 1.85:
                break
            if int(modes[idx]) == CELL_SIDESTEP:
                side_indices.append(idx)
            elif side_indices:
                break

        if not side_indices:
            return None

        i0, i1 = side_indices[0], side_indices[-1]
        approx_center = np.mean(pts[i0 : i1 + 1], axis=0)
        i_pre = max(0, i0 - 2)
        i_post = min(len(pts) - 1, i1 + 2)
        axis = pts[i_post] - pts[i_pre]
        if float(np.linalg.norm(axis)) < 0.08:
            axis = pts[-1] - cur_xy
        norm_a = float(np.linalg.norm(axis))
        if norm_a < 1e-5:
            return None
        axis = axis / norm_a

        # Verify that BOTH left and right solid walls flank `approx_center` (rejects one-sided wall corner grazing!)
        c_ix, c_iy = self.grid_map.world_to_grid(float(approx_center[0]), float(approx_center[1]))
        r_c = int(math.ceil(0.62 / self.grid_map.res))
        solid = self.grid_map.low_log_odds > 0.65
        n_left = np.array([-axis[1], axis[0]], dtype=np.float64)
        has_l, has_r = False, False
        for dx in range(-r_c, r_c + 1):
            for dy in range(-r_c, r_c + 1):
                ix, iy = c_ix + dx, c_iy + dy
                if 0 <= ix < self.grid_map.nx and 0 <= iy < self.grid_map.ny and solid[ix, iy]:
                    rel = self.grid_map.grid_to_world(ix, iy) - approx_center
                    if abs(float(np.dot(rel, axis))) <= 0.28:
                        lat = float(np.dot(rel, n_left))
                        if 0.08 < lat < 0.58:
                            has_l = True
                        elif -0.58 < lat < -0.08:
                            has_r = True
        if not (has_l and has_r):
            return None

        ref_center, ref_axis, half_gap = self.grid_map.refine_doorway_geometry(approx_center, axis)
        if half_gap < 0.0:
            # Reject wide corridors (> 0.62m) or single-wall corners from triggering 90-deg crab lock!
            return None

        ref_axis = self._refine_axis_4theta(cur_xy, ref_center, ref_axis, pts_world_xy_rel, pts_z_w)
        n_left = np.array([-ref_axis[1], ref_axis[0]], dtype=np.float64)

        # Further sharpen center & half-width using exact sub-centimeter live ray hits when both walls are visible!
        if pts_world_xy_rel.shape[0] > 0:
            pts_w = cur_xy[None, :] + pts_world_xy_rel.astype(np.float64)
            rel_c = pts_w - ref_center[None, :]
            along = rel_c @ ref_axis
            lat = rel_c @ n_left
            door_band = (np.abs(along) < 0.30) & (pts_z_w > 0.08) & (pts_z_w < 0.90)
            if np.any(door_band):
                lb = lat[door_band]
                lw = lb[(lb > 0.10) & (lb < 0.55)]
                rw = lb[(lb < -0.10) & (lb > -0.55)]
                if lw.size > 0 and rw.size > 0:
                    yl, yr = float(np.min(lw)), float(np.max(rw))
                    gap_w = yl - yr
                    if (self.spec.sideways_width + 0.04) <= gap_w <= (self.spec.standing_width + 0.10):
                        ref_center = ref_center + 0.5 * (yl + yr) * n_left
                        half_gap = 0.5 * gap_w

        return DoorwayTransitLock(center_xy=ref_center, axis_xy=ref_axis, half_width=half_gap, in_crab_phase=False)

    def _refine_axis_4theta(
        self,
        cur_xy: np.ndarray,
        center_xy: np.ndarray,
        hint_axis: np.ndarray,
        pts_world_xy_rel: np.ndarray,
        pts_z_w: np.ndarray,
    ) -> np.ndarray:
        """Exact SO(2)-equivariant 4-theta orthogonal wall estimator on live 3D ray hits near `center_xy`."""
        if pts_world_xy_rel.shape[0] < 5:
            return hint_axis
        pts_w = cur_xy[None, :] + pts_world_xy_rel.astype(np.float64)
        near_mask = (np.linalg.norm(pts_w - center_xy[None, :], axis=1) < 1.15) & (pts_z_w > 0.08) & (pts_z_w < 0.95)
        near_pts = pts_w[near_mask]
        if near_pts.shape[0] < 5:
            return hint_axis
        d_mat = near_pts[:, None, :] - near_pts[None, :, :]
        lens = np.linalg.norm(d_mat, axis=-1)
        valid = (lens > 0.03) & (lens < 0.32)
        if not np.any(valid):
            return hint_axis
        vi, vj = np.nonzero(valid)
        vecs = d_mat[vi, vj]
        w = lens[vi, vj]
        angles = np.arctan2(vecs[:, 1], vecs[:, 0])
        c4 = float(np.sum(w * np.cos(4.0 * angles)))
        s4 = float(np.sum(w * np.sin(4.0 * angles)))
        if math.hypot(c4, s4) < 1e-4:
            return hint_axis
        phi4 = 0.25 * math.atan2(s4, c4)
        best_dot = -2.0
        best_ax = hint_axis
        for k_rot in range(4):
            cand = phi4 + 0.5 * math.pi * k_rot
            c_vec = np.array([math.cos(cand), math.sin(cand)], dtype=np.float64)
            d_val = float(np.dot(c_vec, hint_axis))
            if d_val > best_dot:
                best_dot = d_val
                best_ax = c_vec
        return best_ax

    def _execute_doorway_transit(
        self,
        cur_xy: np.ndarray,
        yaw: float,
        goal_dist: float,
        pts_world_xy_rel: np.ndarray,
        pts_z_w: np.ndarray,
    ) -> NavigationCommand5D | None:
        """Execute 3-stage physically feasible doorway transit (`staging -> 90-deg centered crab -> clean exit`)."""
        lock = self._door_lock
        assert lock is not None
        # Continuously refine orthogonal doorway axis as the robot approaches dense close-range wall rays!
        if not lock.in_crab_phase or float(np.dot(cur_xy - lock.center_xy, lock.axis_xy)) < 0.05:
            lock.axis_xy = self._refine_axis_4theta(cur_xy, lock.center_xy, lock.axis_xy, pts_world_xy_rel, pts_z_w)
        t_hat = lock.axis_xy
        n_left = np.array([-t_hat[1], t_hat[0]], dtype=np.float64)
        gap_yaw = math.atan2(float(t_hat[1]), float(t_hat[0]))

        rel_robot = cur_xy - lock.center_xy
        s_prog = float(np.dot(rel_robot, t_hat))       # < 0 before doorway, 0 at center, > 0 past doorway
        e_lat_map = float(np.dot(rel_robot, n_left))   # > 0 robot is left of centerline

        # Inspect live obstacle ray hits around the doorway frame in `(t_hat, n_left)` coordinates
        wall_alongside = False
        lat_err_to_center = -e_lat_map
        min_right_wall_dist = 2.0

        front_exit_blocked = False
        if pts_world_xy_rel.shape[0] > 0:
            # `pts_world_xy_rel` is relative to current pelvis `cur_xy`!
            p_rel = pts_world_xy_rel.astype(np.float64)
            p_fwd = p_rel @ t_hat
            p_lat = p_rel @ n_left

            # While approaching the staging point upright (`not in_crab_phase`), refine `half_width` & `center_xy`
            # strictly in the DOORWAY frame (`pts_w - lock.center_xy`), never robot-centered `p_lat` when off-axis!
            if not lock.in_crab_phase:
                rel_door = (cur_xy[None, :] + p_rel) - lock.center_xy[None, :]
                d_along = rel_door @ t_hat
                d_lat = rel_door @ n_left
                stage_rays = (np.abs(d_along) < 0.30) & (pts_z_w > 0.08) & (pts_z_w < 1.05)
                if np.any(stage_rays):
                    ps = d_lat[stage_rays]
                    lws = ps[(ps > 0.10) & (ps < 0.52)]
                    rws = ps[(ps < -0.10) & (ps > -0.52)]
                    if lws.size > 0 and rws.size > 0:
                        yl_s, yr_s = float(np.min(lws)), float(np.max(rws))
                        gw_s = yl_s - yr_s
                        if (self.spec.sideways_width + 0.03) <= gw_s <= (self.spec.standing_width + 0.08):
                            lock.half_width = 0.5 * gw_s
                            lock.center_xy = lock.center_xy + 0.5 * (yl_s + yr_s) * n_left
                            e_lat_map = float(np.dot(cur_xy - lock.center_xy, n_left))
                            lat_err_to_center = -e_lat_map

            # Sample single-wall centering strictly from rays directly opposite the chest (`|p_fwd| < 0.12m`)!
            throat_rays = (np.abs(p_fwd) < 0.12) & (pts_z_w > 0.08) & (pts_z_w < 1.15)
            if np.any(throat_rays):
                pl = p_lat[throat_rays]
                lw = pl[(pl > 0.08) & (pl < 0.55)]
                rw = pl[(pl < -0.08) & (pl > -0.55)]
                if lw.size > 0 and rw.size > 0:
                    yl, yr = float(np.min(lw)), float(np.max(rw))
                    if (self.spec.sideways_width + 0.04) <= (yl - yr) <= (self.spec.standing_width + 0.12):
                        lock.half_width = 0.5 * (yl - yr)
                    lat_err_to_center = 0.5 * (yl + yr)
                    lock.center_xy = lock.center_xy + (e_lat_map + lat_err_to_center) * 0.40 * n_left
                    min_right_wall_dist = abs(yr)
                elif lock.in_crab_phase and rw.size > 0:
                    yr = float(np.max(rw))
                    lat_err_to_center = yr + lock.half_width
                    lock.center_xy = lock.center_xy + (e_lat_map + lat_err_to_center) * 0.35 * n_left
                    min_right_wall_dist = abs(yr)
                elif lock.in_crab_phase and lw.size > 0:
                    yl = float(np.min(lw))
                    lat_err_to_center = yl - lock.half_width
                    lock.center_xy = lock.center_xy + (e_lat_map + lat_err_to_center) * 0.35 * n_left

            # `wall_alongside` checks ONLY lateral doorway jambs (`0.13 < |p_lat| < 0.52`, `-0.42 < p_fwd < 0.20`)
            along_mask = (
                (p_fwd > -0.42)
                & (p_fwd < 0.20)
                & (np.abs(p_lat) > 0.13)
                & (np.abs(p_lat) < 0.52)
                & (pts_z_w > 0.08)
                & (pts_z_w < 1.15)
            )
            if np.any(along_mask):
                wall_alongside = True

            # Detect if a downstream obstacle (pillar/wall) sits right in front of the doorway exit lane
            ahead_obs = (p_fwd > 0.18) & (p_fwd < 0.58) & (np.abs(p_lat) < 0.26) & (pts_z_w > 0.08) & (pts_z_w < 1.15)
            if np.any(ahead_obs):
                front_exit_blocked = True

        # Clean exit completion: hold crab until wrists clear jambs (`0.66m`), or release at `0.48m` if exit lane has a pillar!
        if lock.in_crab_phase and (
            (s_prog > 0.66 and (not wall_alongside))
            or (s_prog > 0.48 and front_exit_blocked)
        ):
            self._door_lock = None
            self._recover_heading = True
            return None

        # Phase 1: Pre-doorway upright staging (walk upright onto doorway axis `0.68m` in front of the gap!)
        if not lock.in_crab_phase:
            if s_prog < -0.70 or (s_prog < -0.52 and abs(e_lat_map) > 0.09):
                stage_pt = lock.center_xy - 0.68 * t_hat
                d_stage = stage_pt - cur_xy
                stage_yaw = math.atan2(float(d_stage[1]), float(d_stage[0]))
                err_y = wrap_to_pi(stage_yaw - yaw)
                wz = self._smooth_wz(2.0 * err_y)
                if abs(err_y) > 0.85:
                    return NavigationCommand5D(0.0, 0.0, wz, self.spec.nominal_pelvis_z, POSTURE_UPRIGHT, goal_dist, False)
                dist_st = float(np.linalg.norm(d_stage))
                vx = float(np.clip(0.55 * min(1.0, dist_st / 0.35) * max(0.3, math.cos(err_y)), 0.14, 0.58))
                vy = float(np.clip(0.30 * math.sin(err_y), -0.22, 0.22))
                return NavigationCommand5D(vx, vy, wz, self.spec.nominal_pelvis_z, POSTURE_UPRIGHT, goal_dist, False)
            lock.in_crab_phase = True

        # Phase 2: Rotate -90 deg relative to `gap_yaw` FIRST, then crab-walk straight along `t_hat`!
        desired_yaw = wrap_to_pi(gap_yaw - 0.5 * math.pi)
        yaw_err_side = wrap_to_pi(desired_yaw - yaw)
        wz = self._smooth_wz(2.2 * yaw_err_side)

        lat_err = lat_err_to_center + self._sidestep_center_bias
        v_lat = float(np.clip(2.4 * lat_err, -0.24, 0.24))

        if abs(yaw_err_side) > 0.14:
            # Gentle 3cm step-back if already close to the jamb (`s_prog > -0.62`) while pivoting 90 deg so wrists clear!
            v_fwd = -0.12 if s_prog > -0.62 else 0.0
        elif abs(lat_err) > 0.045 or min_right_wall_dist < 0.185:
            v_fwd = 0.08
        else:
            v_fwd = 0.40

        # Transform `(v_fwd * t_hat + v_lat * n_left)` from world XY into current robot body frame `(vx, vy)`
        v_wx = v_fwd * float(t_hat[0]) + v_lat * float(n_left[0])
        v_wy = v_fwd * float(t_hat[1]) + v_lat * float(n_left[1])
        cy, sy = math.cos(yaw), math.sin(yaw)
        vx = float(np.clip(cy * v_wx + sy * v_wy, -self.max_vx, self.max_vx))
        vy = float(np.clip(-sy * v_wx + cy * v_wy, -self.max_vy, self.max_vy))
        return NavigationCommand5D(vx, vy, wz, self.spec.nominal_pelvis_z, POSTURE_SIDESTEP, goal_dist, False)

    def compute_command(
        self,
        pelvis_pos_w: np.ndarray,
        pelvis_quat_wxyz: np.ndarray,
        goal_xy_w: tuple[float, float] | np.ndarray | None = None,
        raw_ray_dists: np.ndarray | None = None,
    ) -> NavigationCommand5D:
        """Compute physically-feasible 5D locomotion command at 10Hz strictly from onboard pose & 105 3D rays."""
        if raw_ray_dists is None:
            raise ValueError("`raw_ray_dists` (105-ray tensor) is required for onboard navigation.")

        if goal_xy_w is not None:
            gx, gy = float(goal_xy_w[0]), float(goal_xy_w[1])
        elif self._anchored_goal_xy is not None:
            gx, gy = self._anchored_goal_xy
        else:
            raise ValueError("Either `goal_xy_w` or `set_relative_goal_body(...)` must specify a navigation target.")

        rx, ry, rz = float(pelvis_pos_w[0]), float(pelvis_pos_w[1]), float(pelvis_pos_w[2])
        cur_xy = np.array([rx, ry], dtype=np.float64)
        goal_xy = np.array([gx, gy], dtype=np.float64)
        goal_dist = float(np.linalg.norm(goal_xy - cur_xy))

        if goal_dist <= self.goal_tolerance:
            self._prev_wz = 0.0
            self._door_lock = None
            return NavigationCommand5D(0.0, 0.0, 0.0, self.spec.nominal_pelvis_z, POSTURE_UPRIGHT, goal_dist, True)

        self._tick += 1
        yaw = quat_wxyz_to_yaw_np(pelvis_quat_wxyz)
        cy, sy = math.cos(yaw), math.sin(yaw)

        # 1. Update online 2.5D traversability map strictly from onboard 105-ray scan
        self.grid_map.integrate_scan(pelvis_pos_w, pelvis_quat_wxyz, raw_ray_dists, self.enable_multiposture)

        # 2. Extract 3D hit point cloud relative to pelvis for sub-centimeter doorway/overhang precision
        hit_mask = raw_ray_dists < (self.ray_cfg.max_range - 1e-3)
        pts_local = self._local_dirs[hit_mask] * raw_ray_dists[hit_mask, None]
        sensor_z_w = rz + float(self.spec.sensor_offset_torso[2])
        fwd_off = float(self.spec.sensor_offset_torso[0])
        pts_world_xy_rel = np.zeros((pts_local.shape[0], 2), dtype=np.float32)
        if pts_local.shape[0] > 0:
            lx = pts_local[:, 0] + fwd_off
            ly = pts_local[:, 1]
            pts_world_xy_rel[:, 0] = cy * lx - sy * ly
            pts_world_xy_rel[:, 1] = sy * lx + cy * ly
        pts_z_w = pts_local[:, 2] + sensor_z_w if pts_local.shape[0] > 0 else np.empty((0,), dtype=np.float32)

        # 3. Replan multi-posture feasible A* path when needed
        if self._path_needs_replan(cur_xy, goal_xy):
            self.planned_path_xy, self.planned_modes = self.grid_map.plan_feasible_astar(cur_xy, goal_xy)

        carrot_xy, i_near, path_tan = self._select_carrot_along_path(cur_xy, lookahead_m=0.58)

        # 4. Priority A: Active or newly detected narrow doorway transit (`POSTURE_SIDESTEP`)
        if self.enable_multiposture and self._crouch_hold_steps == 0:
            if self._door_lock is None:
                self._door_lock = self._detect_upcoming_doorway_on_path(cur_xy, i_near, pts_world_xy_rel, pts_z_w)
            if self._door_lock is not None:
                door_cmd = self._execute_doorway_transit(cur_xy, yaw, goal_dist, pts_world_xy_rel, pts_z_w)
                if door_cmd is not None:
                    return door_cmd

        # 5. Priority B: Suspended low overhang detection along planned path tangent (`POSTURE_CROUCH`)
        crouch_needed = False
        min_ceil_ahead = 2.5
        if self.enable_multiposture:
            # Check both 2.5D map cells along upcoming 0.80m of path AND live upper rays along `path_tan`
            acc_c = 0.0
            for idx in range(i_near, len(self.planned_path_xy)):
                if idx > i_near:
                    acc_c += float(np.linalg.norm(self.planned_path_xy[idx] - self.planned_path_xy[idx - 1]))
                if acc_c > 0.82:
                    break
                if int(self.planned_modes[idx]) == CELL_CROUCH:
                    crouch_needed = True
                    ix, iy = self.grid_map.world_to_grid(
                        float(self.planned_path_xy[idx, 0]), float(self.planned_path_xy[idx, 1])
                    )
                    min_ceil_ahead = min(min_ceil_ahead, float(self.grid_map.eff_ceil_z[ix, iy]))

            # Keep ducking ONLY over verified genuine overhang cells (`eff_ceil_z`), never false tall-wall faces!
            rix, riy = self.grid_map.world_to_grid(rx, ry)
            local_ceil = float(
                np.min(
                    self.grid_map.eff_ceil_z[
                        max(0, rix - 4) : min(self.grid_map.nx, rix + 5),
                        max(0, riy - 4) : min(self.grid_map.ny, riy + 5),
                    ]
                )
            )
            if local_ceil < self.grid_map.crouch_ceil_max and self.grid_map.dist_to_solid[rix, riy] >= self.grid_map.r_upright:
                crouch_needed = True
                min_ceil_ahead = min(min_ceil_ahead, local_ceil)

            # Live ray confirmation along local path tangent `path_tan`
            if pts_world_xy_rel.shape[0] > 0:
                n_tan = np.array([-path_tan[1], path_tan[0]], dtype=np.float64)
                p_fwd = pts_world_xy_rel @ path_tan
                p_lat = pts_world_xy_rel @ n_tan
                low_block = (p_fwd > -0.15) & (p_fwd < 1.15) & (np.abs(p_lat) < 0.35) & (pts_z_w > 0.08) & (pts_z_w < 0.78)
                hi_beam = (p_fwd > -0.25) & (p_fwd < 0.85) & (np.abs(p_lat) < 0.22) & (pts_z_w >= 0.84) & (pts_z_w < self.grid_map.crouch_ceil_max)
                if np.any(hi_beam) and (not np.any(low_block)):
                    crouch_needed = True
                    min_ceil_ahead = min(min_ceil_ahead, float(np.min(pts_z_w[hi_beam])))

        if crouch_needed:
            self._crouch_hold_steps = max(self._crouch_hold_steps, 10)
        elif self._crouch_hold_steps > 0:
            self._crouch_hold_steps -= 1

        # Gentle close-range (< 0.62m) lateral safety nudge shared by BOTH crouch & upright modes so corners never brush wrists
        nudge_y = 0.0
        if pts_local.shape[0] > 0:
            near_side = (pts_z_w > 0.08) & (pts_z_w < 1.15) & (pts_local[:, 0] > -0.15) & (pts_local[:, 0] < 0.62) & (np.abs(pts_local[:, 1]) < 0.48)
            if np.any(near_side):
                sy_pts = pts_local[near_side, 1]
                l_close = sy_pts[sy_pts > 0.0]
                r_close = sy_pts[sy_pts <= 0.0]
                if l_close.size > 0:
                    d_l = float(np.min(l_close))
                    nudge_y -= max(0.0, 0.48 - d_l) * 0.90
                if r_close.size > 0:
                    d_r = float(np.min(np.abs(r_close)))
                    nudge_y += max(0.0, 0.48 - d_r) * 0.90

        carrot_yaw = math.atan2(float(carrot_xy[1] - ry), float(carrot_xy[0] - rx))
        carrot_err = wrap_to_pi(carrot_yaw - yaw)

        if self._crouch_hold_steps > 0:
            # Align with corridor entrance BEFORE ducking forward if approaching at a steep angle
            if abs(carrot_err) > 0.45 and local_ceil >= self.grid_map.crouch_ceil_max:
                wz = self._smooth_wz(2.0 * carrot_err)
                return NavigationCommand5D(0.0, 0.0, wz, self.spec.nominal_pelvis_z, POSTURE_UPRIGHT, goal_dist, False)

            head_to_pelvis = self.spec.standing_head_z - self.spec.nominal_pelvis_z
            eff_c = min(min_ceil_ahead, self.grid_map.crouch_ceil_max - 0.02)
            safe_pelvis = float(
                np.clip(eff_c - head_to_pelvis - 0.07, self.spec.crouch_pelvis_z, self.spec.nominal_pelvis_z - 0.14)
            )
            steer_c = carrot_err + float(np.clip(nudge_y, -0.35, 0.35))
            wz = self._smooth_wz(1.65 * steer_c)
            vx = float(np.clip(0.42 * max(0.35, math.cos(steer_c)), 0.18, 0.42))
            vy = float(np.clip(0.24 * math.sin(steer_c) + 0.30 * nudge_y, -0.18, 0.18))
            return NavigationCommand5D(vx, vy, wz, safe_pelvis, POSTURE_CROUCH, goal_dist, False)

        # 6. Priority C: Upright pure-pursuit carrot tracking + post-sidestep / sharp-turn in-place alignment
        if self._recover_heading:
            if abs(carrot_err) < 0.24:
                self._recover_heading = False
            else:
                wz = self._smooth_wz(2.2 * carrot_err)
                return NavigationCommand5D(0.0, 0.0, wz, self.spec.nominal_pelvis_z, POSTURE_UPRIGHT, goal_dist, False)

        if abs(carrot_err) > 1.05:
            # Pivot cleanly in place when path bends > 60 deg (e.g. reversing out of U-shaped dead-end pocket!)
            wz = self._smooth_wz(2.1 * carrot_err)
            return NavigationCommand5D(0.0, 0.0, wz, self.spec.nominal_pelvis_z, POSTURE_UPRIGHT, goal_dist, False)

        steer_angle = carrot_err + float(np.clip(nudge_y, -0.35, 0.35))
        speed_scale = min(1.0, goal_dist / 0.75)
        turn_slowdown = max(0.45, math.cos(steer_angle))
        vx = float(np.clip(self.max_vx * speed_scale * turn_slowdown, 0.18, self.max_vx))
        vy = float(np.clip(0.32 * self.max_vy * math.sin(steer_angle) + 0.35 * nudge_y, -self.max_vy, self.max_vy))
        wz = self._smooth_wz(1.75 * steer_angle)
        return NavigationCommand5D(vx, vy, wz, self.spec.nominal_pelvis_z, POSTURE_UPRIGHT, goal_dist, False)
