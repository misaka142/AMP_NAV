"""Egocentric Online 2.5D Traversability Mapping & Physically-Feasible Multi-Posture Path Planner.

First-principles design for mapless humanoid obstacle-avoidance navigation (focused on AgiBot Lingxi X2 & Unitree G1):
1. Purely onboard perception (NO ground-truth obstacle map access):
   Integrates 105-ray 3D frustum scans (`[-28, -14, 0, +14, +28]` deg) via vectorized ray free-space carving +
   dual-layer occupancy (`low_occ` for floor-standing walls/pillars `z in [0.08, 0.86]m` vs `ceil_z` for suspended
   overhang beams `z in [0.87, 1.36]m`).
2. Dual-scale configuration-space traversability & intelligent cost trade-off:
   - Solid obstacle inflation blocks unsafe proximity (`d_clear < R_thin`),
   - Narrow passages (`R_thin <= d_clear < R_upright`, e.g. 0.40~0.54m doorways) are marked `POSTURE_SIDESTEP` with
     elevated traversal cost so `A*` naturally stays wide around open pillars/walls, yet automatically threads the
     exact medial centerline of a narrow doorway when solid walls block direct passage!
   - Low-ceiling passages (`d_clear >= R_upright` and `crouch_head + 0.03 <= ceil_z < standing_head - 0.03`) are marked
     `POSTURE_CROUCH`.
3. Humanoid physical feasibility guarantees:
   - Doorway manifold alignment: extracts true doorway center & passage axis `t_hat` from the 2.5D map (works for ANY
     off-axis position or doorway orientation), guiding the robot upright to a pre-doorway staging point first,
     rotating 90 deg in place, crab-walking straight along `t_hat` with live single-wall blind-spot centering, and
     exiting cleanly before pivoting back.
   - Overhang pre-ducking margin: lowers pelvis smoothly 0.65m ahead of low ceilings and holds until fully clear.
   - Line-of-sight string-pulling + bounded-curvature pure-pursuit carrot steering for natural turning gaits.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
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
    build_local_ray_directions_np,
    quat_wxyz_to_yaw_np,
)


def wrap_to_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


# Grid cell traversability classes
CELL_FREE_UPRIGHT = 0
CELL_CROUCH = 1
CELL_SIDESTEP = 2
CELL_BLOCKED = 3


@dataclass
class DoorwayTransitLock:
    """Active physically-feasible 3-phase transit plan across an arbitrary narrow doorway."""

    center_xy: np.ndarray        # (2,) world XY of doorway midpoint
    axis_xy: np.ndarray          # (2,) unit tangent vector pointing from entry side toward exit side
    half_width: float            # Estimated half gap width (m), typically ~0.22m
    in_crab_phase: bool = False  # False = approaching pre-door staging point upright; True = 90-deg crab traversal


class Online25DTraversabilityMap:
    """Lightweight sliding/bounded 2.5D egocentric occupancy & clearance map updated at 10Hz from 105 3D rays."""

    def __init__(
        self,
        spec: EmbodimentSpec,
        x_bounds: tuple[float, float] = (-1.1, 7.8),
        y_bounds: tuple[float, float] = (-2.45, 2.45),
        resolution: float = 0.05,
        ray_cfg: MultiLayerRayCfg = DEFAULT_RAY_CFG,
    ) -> None:
        self.spec = spec
        self.x_min, self.x_max = float(x_bounds[0]), float(x_bounds[1])
        self.y_min, self.y_max = float(y_bounds[0]), float(y_bounds[1])
        self.res = float(resolution)
        self.nx = int(round((self.x_max - self.x_min) / self.res))
        self.ny = int(round((self.y_max - self.y_min) / self.res))
        self.ray_cfg = ray_cfg
        self._local_dirs = build_local_ray_directions_np(ray_cfg)

        # Dual-layer 2.5D representation:
        # - `low_log_odds`: floor-to-chest solid obstacle evidence (`z in [0.08, 0.85]m`)
        # - `ceil_z`: minimum observed suspended overhang height (`z in [0.86, 1.38]m`)
        self.low_log_odds = np.zeros((self.nx, self.ny), dtype=np.float32)
        self.ceil_z = np.full((self.nx, self.ny), 2.50, dtype=np.float32)
        self.eff_ceil_z = np.full((self.nx, self.ny), 2.50, dtype=np.float32)
        self.dist_to_solid = np.full((self.nx, self.ny), 2.50, dtype=np.float32)
        self.cell_mode = np.zeros((self.nx, self.ny), dtype=np.uint8)

        # Precompute radial distance kernel offsets up to 0.72m (9 cells) for fast vectorized distance transform
        max_r_cells = int(math.ceil(0.72 / self.res))
        offsets: list[tuple[int, int, float]] = []
        for dx in range(-max_r_cells, max_r_cells + 1):
            for dy in range(-max_r_cells, max_r_cells + 1):
                d_m = math.hypot(dx, dy) * self.res
                if d_m <= 0.72:
                    offsets.append((dx, dy, d_m))
        offsets.sort(key=lambda item: item[2])
        self._dt_offsets = offsets

        # Precompute ray sample distances for vectorized free-space carving (every 6 cm up to max_range)
        self._carve_steps = np.arange(0.16, ray_cfg.max_range - 0.06, 0.06, dtype=np.float32)

        # Embodiment C-space thresholds on fine 0.05m grid (quantization error <= 2.5cm):
        # `r_upright = 0.33m` keeps upright/crouch shoulders/wrists >= 5cm clear of all walls/corners,
        # while `r_thin = 0.145m` guarantees 0.42..0.50m narrow doorways (`dist ~ 0.20..0.22m`) NEVER get quantized shut!
        self.r_upright: float = 0.345 if spec.robot_name == "g1" else 0.365
        self.r_thin: float = 0.140 if spec.robot_name == "g1" else 0.145
        self.crouch_ceil_max: float = spec.standing_head_z - 0.04
        self.crouch_ceil_min: float = 0.88

    def reset(self) -> None:
        self.low_log_odds.fill(0.0)
        self.ceil_z.fill(2.50)
        self.eff_ceil_z.fill(2.50)
        self.dist_to_solid.fill(2.50)
        self.cell_mode.fill(CELL_FREE_UPRIGHT)

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        ix = int(np.clip(math.floor((x - self.x_min) / self.res), 0, self.nx - 1))
        iy = int(np.clip(math.floor((y - self.y_min) / self.res), 0, self.ny - 1))
        return ix, iy

    def grid_to_world(self, ix: int, iy: int) -> np.ndarray:
        return np.array(
            [self.x_min + (ix + 0.5) * self.res, self.y_min + (iy + 0.5) * self.res],
            dtype=np.float64,
        )

    def integrate_scan(
        self,
        pelvis_pos_w: np.ndarray,
        pelvis_quat_wxyz: np.ndarray,
        raw_ray_dists: np.ndarray,
        enable_multiposture: bool = True,
    ) -> None:
        """Update 2.5D occupancy & clearance grid from a single 105-ray egocentric scan."""
        yaw = quat_wxyz_to_yaw_np(pelvis_quat_wxyz)
        cy, sy = math.cos(yaw), math.sin(yaw)
        fwd_off = float(self.spec.sensor_offset_torso[0])
        z_sens = float(pelvis_pos_w[2]) + float(self.spec.sensor_offset_torso[2])
        ox = float(pelvis_pos_w[0]) + cy * fwd_off
        oy = float(pelvis_pos_w[1]) + sy * fwd_off

        ld = self._local_dirs
        wx = cy * ld[:, 0] - sy * ld[:, 1]
        wy = sy * ld[:, 0] + cy * ld[:, 1]
        wz = ld[:, 2]

        # 1. Vectorized free-space carving along rays before hit distance (clears dynamic noise & confirms under-beam space!)
        dists = raw_ray_dists.astype(np.float32)
        s_grid = self._carve_steps[None, :]  # (1, S)
        valid_carve = s_grid < (dists[:, None] - 0.07)
        z_carve = z_sens + wz[:, None] * s_grid
        low_band_carve = valid_carve & (z_carve >= 0.16) & (z_carve <= 0.84)
        if np.any(low_band_carve):
            r_idx, s_idx = np.nonzero(low_band_carve)
            s_vals = self._carve_steps[s_idx]
            cx = ox + wx[r_idx] * s_vals
            cy_pts = oy + wy[r_idx] * s_vals
            ix = np.floor((cx - self.x_min) / self.res).astype(np.int32)
            iy = np.floor((cy_pts - self.y_min) / self.res).astype(np.int32)
            in_b = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
            self.low_log_odds[ix[in_b], iy[in_b]] = np.maximum(
                -2.0, self.low_log_odds[ix[in_b], iy[in_b]] - 0.45
            )

        # Always keep the robot's immediate standing footprint free of spurious self/ground hits
        rix, riy = self.world_to_grid(float(pelvis_pos_w[0]), float(pelvis_pos_w[1]))
        self.low_log_odds[max(0, rix - 1) : min(self.nx, rix + 2), max(0, riy - 1) : min(self.ny, riy + 2)] = -2.0

        # 2. Integrate obstacle surface hit points into low solid layer vs upper ceiling layer
        hit_mask = dists < (self.ray_cfg.max_range - 1e-3)
        if np.any(hit_mask):
            hd = dists[hit_mask]
            hx = ox + wx[hit_mask] * hd
            hy = oy + wy[hit_mask] * hd
            hz = z_sens + wz[hit_mask] * hd

            ix = np.floor((hx - self.x_min) / self.res).astype(np.int32)
            iy = np.floor((hy - self.y_min) / self.res).astype(np.int32)
            in_b = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)

            # Floor-standing solid obstacles (`0.09m <= z <= 0.85m`; 9cm margin ignores flat floor z=0 hits)
            low_hit = in_b & (hz >= 0.09) & (hz <= 0.85)
            if np.any(low_hit):
                np.add.at(self.low_log_odds, (ix[low_hit], iy[low_hit]), 1.35)
                np.clip(self.low_log_odds, -2.0, 5.0, out=self.low_log_odds)

            # Suspended overhang hits (`0.86m <= z <= 1.36m`)
            hi_hit = in_b & (hz > 0.85) & (hz <= 1.36)
            if np.any(hi_hit):
                np.minimum.at(self.ceil_z, (ix[hi_hit], iy[hi_hit]), hz[hi_hit])

        # 3. Recompute local Euclidean distance field & 4-mode traversability classification
        self._update_traversability_classes(enable_multiposture=enable_multiposture)

    def _update_traversability_classes(self, enable_multiposture: bool = True) -> None:
        solid = self.low_log_odds > 0.65
        dist = np.full((self.nx, self.ny), 0.75, dtype=np.float32)
        dist[solid] = 0.0

        occ_x, occ_y = np.nonzero(solid)
        if occ_x.size > 0:
            for dx, dy, d_m in self._dt_offsets:
                if dx == 0 and dy == 0:
                    continue
                nx_i = occ_x + dx
                ny_i = occ_y + dy
                valid = (nx_i >= 0) & (nx_i < self.nx) & (ny_i >= 0) & (ny_i < self.ny)
                if np.any(valid):
                    vx_i, vy_i = nx_i[valid], ny_i[valid]
                    dist[vx_i, vy_i] = np.minimum(dist[vx_i, vy_i], d_m)

        self.dist_to_solid = dist

        # Only cells confirmed FREE at floor/leg height (`low_log_odds < -0.25`) AND far enough from solid walls
        # (`dist >= 0.26m`) can hold a genuine suspended overhang! Tall floor-standing walls also get upper ray hits
        # (`0.86..1.36m`) on their vertical faces — masking those out prevents false crouch-ducking near tall walls!
        genuine_overhang = (
            (self.ceil_z < self.crouch_ceil_max)
            & (self.low_log_odds < -0.25)
            & (dist >= 0.26)
        )
        eff_ceil = np.full((self.nx, self.ny), 2.50, dtype=np.float32)
        cx_i, cy_i = np.nonzero(genuine_overhang)
        if cx_i.size > 0:
            c_vals = self.ceil_z[cx_i, cy_i]
            for dx in range(-4, 5):
                for dy in range(-4, 5):
                    nx_i = cx_i + dx
                    ny_i = cy_i + dy
                    valid = (nx_i >= 0) & (nx_i < self.nx) & (ny_i >= 0) & (ny_i < self.ny)
                    if np.any(valid):
                        np.minimum.at(eff_ceil, (nx_i[valid], ny_i[valid]), c_vals[valid])
        self.eff_ceil_z = eff_ceil

        mode = np.full((self.nx, self.ny), CELL_FREE_UPRIGHT, dtype=np.uint8)
        if not enable_multiposture:
            # Phase-1 upright-only planner: both low overhangs and narrow doorways are impassable!
            blocked = (dist < self.r_upright) | (eff_ceil < self.crouch_ceil_max)
            mode[blocked] = CELL_BLOCKED
        else:
            # 1) Too tight even for sideways chest profile, OR ceiling lower than deep crouch head height -> BLOCKED
            blocked = (dist < self.r_thin) | (eff_ceil < self.crouch_ceil_min)
            mode[blocked] = CELL_BLOCKED

            # 2) Narrow passage (`r_thin <= dist < r_upright`) -> SIDESTEP (only if ceiling allows standing sidestep!)
            narrow = (~blocked) & (dist < self.r_upright)
            # Cannot simultaneously stand tall to sidestep AND deep-crouch under a low beam
            impossible_combo = narrow & (eff_ceil < self.crouch_ceil_max)
            mode[impossible_combo] = CELL_BLOCKED
            mode[narrow & (~impossible_combo)] = CELL_SIDESTEP

            # 3) Wide enough horizontally (`dist >= r_upright`) but low suspended ceiling -> CROUCH
            crouch_zone = (~blocked) & (dist >= self.r_upright) & (eff_ceil < self.crouch_ceil_max)
            mode[crouch_zone] = CELL_CROUCH

        self.cell_mode = mode

    def find_nearest_unblocked(self, ix: int, iy: int, max_radius: int = 8) -> tuple[int, int]:
        """Project start/goal out of inflated obstacle boundary if slightly inside C-space margin."""
        if self.cell_mode[ix, iy] != CELL_BLOCKED:
            return ix, iy
        best = (ix, iy)
        best_d = -1.0
        for r in range(1, max_radius + 1):
            found = False
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    nx_i, ny_i = ix + dx, iy + dy
                    if 0 <= nx_i < self.nx and 0 <= ny_i < self.ny:
                        if self.cell_mode[nx_i, ny_i] != CELL_BLOCKED:
                            if self.dist_to_solid[nx_i, ny_i] > best_d:
                                best_d = float(self.dist_to_solid[nx_i, ny_i])
                                best = (nx_i, ny_i)
                                found = True
            if found:
                return best
        return best

    def plan_feasible_astar(
        self,
        start_xy: np.ndarray,
        goal_xy: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run multi-posture clearance-weighted 8-connected A* and return `(waypoints_w (K, 2), modes (K,))`."""
        s_ix, s_iy = self.world_to_grid(float(start_xy[0]), float(start_xy[1]))
        g_ix, g_iy = self.world_to_grid(float(goal_xy[0]), float(goal_xy[1]))
        s_ix, s_iy = self.find_nearest_unblocked(s_ix, s_iy, max_radius=10)
        g_ix, g_iy = self.find_nearest_unblocked(g_ix, g_iy, max_radius=10)

        if (s_ix, s_iy) == (g_ix, g_iy):
            return np.array([goal_xy[:2]], dtype=np.float64), np.array([CELL_FREE_UPRIGHT], dtype=np.uint8)

        nx, ny = self.nx, self.ny
        mode_grid = self.cell_mode
        dist_grid = self.dist_to_solid

        g_cost = np.full((nx, ny), np.inf, dtype=np.float32)
        parent_x = np.full((nx, ny), -1, dtype=np.int16)
        parent_y = np.full((nx, ny), -1, dtype=np.int16)

        g_cost[s_ix, s_iy] = 0.0
        h0 = math.hypot(g_ix - s_ix, g_iy - s_iy)
        open_heap: list[tuple[float, int, int]] = [(h0, s_ix, s_iy)]

        neighbors = (
            (1, 0, 1.0),
            (-1, 0, 1.0),
            (0, 1, 1.0),
            (0, -1, 1.0),
            (1, 1, 1.41421356),
            (1, -1, 1.41421356),
            (-1, 1, 1.41421356),
            (-1, -1, 1.41421356),
        )

        reached = False
        closest_node = (s_ix, s_iy)
        closest_h = h0

        while open_heap:
            f_pop, cx, cy = heapq.heappop(open_heap)
            if (cx, cy) == (g_ix, g_iy):
                reached = True
                break

            cur_g = float(g_cost[cx, cy])
            # Skip stale heap entries immediately (prevents O(N^2) slowdown on deep dead-end searches!)
            if f_pop > cur_g + 1.05 * math.hypot(g_ix - cx, g_iy - cy) + 1e-3:
                continue

            for dx, dy, step_len in neighbors:
                qx, qy = cx + dx, cy + dy
                if not (0 <= qx < nx and 0 <= qy < ny):
                    continue
                m = int(mode_grid[qx, qy])
                if m == CELL_BLOCKED:
                    continue
                # Prevent diagonal corner-cutting across blocked cells
                if dx != 0 and dy != 0:
                    if mode_grid[cx + dx, cy] == CELL_BLOCKED or mode_grid[cx, cy + dy] == CELL_BLOCKED:
                        continue

                d_obs = float(dist_grid[qx, qy])
                if m == CELL_FREE_UPRIGHT:
                    cushion = max(0.0, 0.70 - d_obs)
                    mult = 1.0 + 18.0 * cushion * cushion
                elif m == CELL_CROUCH:
                    # Strong centering inside overhang tunnels prevents diagonal corner-cutting against tunnel side walls
                    cushion = max(0.0, 0.72 - d_obs)
                    mult = 1.55 + 24.0 * cushion * cushion
                else:
                    # CELL_SIDESTEP: penalty `5.2` keeps upright paths wide around single corners (2-cell detour = +2 < 5.2)
                    # while remaining much cheaper than absurd >4m out-of-room detours when facing a narrow doorway!
                    ridge_bias = max(0.0, 0.24 - d_obs) * 18.0
                    mult = 5.2 + ridge_bias

                cand_g = cur_g + step_len * mult
                if cand_g < float(g_cost[qx, qy]):
                    g_cost[qx, qy] = cand_g
                    parent_x[qx, qy] = cx
                    parent_y[qx, qy] = cy
                    h = math.hypot(g_ix - qx, g_iy - qy)
                    if h < closest_h:
                        closest_h = h
                        closest_node = (qx, qy)
                    heapq.heappush(open_heap, (cand_g + 1.05 * h, qx, qy))

        end_x, end_y = (g_ix, g_iy) if reached else closest_node
        cells: list[tuple[int, int]] = []
        tx, ty = end_x, end_y
        while tx >= 0 and ty >= 0:
            cells.append((tx, ty))
            if (tx, ty) == (s_ix, s_iy):
                break
            px_i = int(parent_x[tx, ty])
            py_i = int(parent_y[tx, ty])
            tx, ty = px_i, py_i
        cells.reverse()

        if len(cells) <= 1:
            return np.array([goal_xy[:2]], dtype=np.float64), np.array([CELL_FREE_UPRIGHT], dtype=np.uint8)

        raw_pts = np.array([self.grid_to_world(ix, iy) for ix, iy in cells], dtype=np.float64)
        if reached:
            raw_pts[-1] = np.array([float(goal_xy[0]), float(goal_xy[1])], dtype=np.float64)
        raw_modes = np.array([mode_grid[ix, iy] for ix, iy in cells], dtype=np.uint8)
        return self._smooth_upright_segments(raw_pts, raw_modes, cells)

    def _line_is_wide_upright(self, c0: tuple[int, int], c1: tuple[int, int]) -> bool:
        """Check if straight segment between two grid cells stays strictly inside wide upright clearance."""
        x0, y0 = c0
        x1, y1 = c1
        steps = max(abs(x1 - x0), abs(y1 - y0))
        if steps <= 1:
            return True
        min_safe = self.r_upright + 0.08
        for k in range(1, steps):
            u = float(k) / float(steps)
            ix = int(round(x0 + u * (x1 - x0)))
            iy = int(round(y0 + u * (y1 - y0)))
            if self.cell_mode[ix, iy] != CELL_FREE_UPRIGHT or self.dist_to_solid[ix, iy] < min_safe:
                return False
        return True

    def _smooth_upright_segments(
        self,
        pts: np.ndarray,
        modes: np.ndarray,
        cells: list[tuple[int, int]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """String-pull jagged grid staircase ONLY across wide upright spans while preserving crouch/doorway geometry!"""
        n = len(pts)
        if n <= 2:
            return pts, modes

        keep_indices = [0]
        cur = 0
        while cur < n - 1:
            if modes[cur] != CELL_FREE_UPRIGHT:
                cur += 1
                keep_indices.append(cur)
                continue
            # Look ahead up to 22 cells (~1.1m) for a clean line-of-sight shortcut
            furthest = cur + 1
            max_j = min(n - 1, cur + 22)
            for j in range(cur + 2, max_j + 1):
                if modes[j] != CELL_FREE_UPRIGHT:
                    break
                if self._line_is_wide_upright(cells[cur], cells[j]):
                    furthest = j
            cur = furthest
            keep_indices.append(cur)

        # Resample long straight upright shortcuts every 0.16m so pure-pursuit carrot tracking stays uniform
        out_pts: list[np.ndarray] = [pts[keep_indices[0]]]
        out_modes: list[int] = [int(modes[keep_indices[0]])]
        for idx_a, idx_b in zip(keep_indices[:-1], keep_indices[1:]):
            pa, pb = pts[idx_a], pts[idx_b]
            seg_len = float(np.linalg.norm(pb - pa))
            m_b = int(modes[idx_b])
            if seg_len > 0.20 and modes[idx_a] == CELL_FREE_UPRIGHT and m_b == CELL_FREE_UPRIGHT:
                n_sub = int(math.ceil(seg_len / 0.16))
                for s_i in range(1, n_sub + 1):
                    u = float(s_i) / float(n_sub)
                    out_pts.append((1.0 - u) * pa + u * pb)
                    out_modes.append(CELL_FREE_UPRIGHT)
            else:
                out_pts.append(pb)
                out_modes.append(m_b)

        return np.array(out_pts, dtype=np.float64), np.array(out_modes, dtype=np.uint8)

    def refine_doorway_geometry(
        self,
        approx_center: np.ndarray,
        approx_axis: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Extract exact orthogonal doorway passage axis, midpoint, and half-width from flanking solid wall cells."""
        fwd_hint = approx_axis / max(float(np.linalg.norm(approx_axis)), 1e-6)
        n_hint = np.array([-fwd_hint[1], fwd_hint[0]], dtype=np.float64)

        c_ix, c_iy = self.world_to_grid(float(approx_center[0]), float(approx_center[1]))
        r_cells = int(math.ceil(0.65 / self.res))
        solid = self.low_log_odds > 0.65

        best_l_pt: np.ndarray | None = None
        best_l_d = 10.0
        best_r_pt: np.ndarray | None = None
        best_r_d = 10.0

        wall_pts: list[np.ndarray] = []
        for dx in range(-r_cells, r_cells + 1):
            for dy in range(-r_cells, r_cells + 1):
                ix, iy = c_ix + dx, c_iy + dy
                if 0 <= ix < self.nx and 0 <= iy < self.ny and solid[ix, iy]:
                    pw = self.grid_to_world(ix, iy)
                    rel = pw - approx_center
                    lat = float(np.dot(rel, n_hint))
                    d_euclid = float(np.linalg.norm(rel))
                    if d_euclid <= 0.72:
                        wall_pts.append(pw)
                    if lat > 0.08 and d_euclid < best_l_d:
                        best_l_d = d_euclid
                        best_l_pt = pw
                    elif lat < -0.08 and d_euclid < best_r_d:
                        best_r_d = d_euclid
                        best_r_pt = pw

        if best_l_pt is not None and best_r_pt is not None:
            span_vec = best_l_pt - best_r_pt
            span_len = float(np.linalg.norm(span_vec))
            if 0.34 <= span_len <= 0.62:
                # Fit dominant wall tangent via 2D PCA across flanking wall cells (eliminates 1-cell 6.3-deg staircase tilt!)
                if len(wall_pts) >= 6:
                    W = np.array(wall_pts, dtype=np.float64)
                    Wc = W - np.mean(W, axis=0, keepdims=True)
                    cov = Wc.T @ Wc
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    if eigvals[1] > 2.2 * max(eigvals[0], 1e-6):
                        wall_tan = eigvecs[:, 1]  # Principal wall direction (= doorway lateral direction)
                        n_left = wall_tan if float(np.dot(wall_tan, span_vec)) >= 0.0 else -wall_tan
                    else:
                        n_left = span_vec / span_len
                else:
                    n_left = span_vec / span_len

                true_axis = np.array([n_left[1], -n_left[0]], dtype=np.float64)
                if float(np.dot(true_axis, fwd_hint)) < 0.0:
                    true_axis = -true_axis
                    n_left = -n_left

                # Project left/right jamb extrema cleanly onto orthogonal `n_left` for sub-centimeter gap center
                l_projs = [float(np.dot(p - approx_center, n_left)) for p in wall_pts if 0.08 < float(np.dot(p - approx_center, n_left)) < 0.58 and abs(float(np.dot(p - approx_center, true_axis))) < 0.26]
                r_projs = [float(np.dot(p - approx_center, n_left)) for p in wall_pts if -0.58 < float(np.dot(p - approx_center, n_left)) < -0.08 and abs(float(np.dot(p - approx_center, true_axis))) < 0.26]
                if l_projs and r_projs:
                    dl_min, dr_max = min(l_projs), max(r_projs)
                    refined_center = approx_center + 0.5 * (dl_min + dr_max) * n_left
                    half_gap = float(np.clip(0.5 * (dl_min - dr_max) - 0.025, 0.19, 0.26))
                else:
                    refined_center = 0.5 * (best_l_pt + best_r_pt)
                    half_gap = float(np.clip(0.5 * span_len - 0.03, 0.19, 0.26))
                return refined_center, true_axis, half_gap

        return approx_center.copy(), fwd_hint, -1.0
