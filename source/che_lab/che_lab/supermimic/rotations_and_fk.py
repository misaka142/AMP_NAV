"""Pure-PyTorch FP32 Differentiable 3D Rotations & Cross-Embodiment MuJoCo-Tree Forward Kinematics.

Zero IsaacLab dependency: supports both Unitree G1 (with fixed links such as `head_link` and `rubber_hand`)
and AgiBot Lingxi X2 (with extra locked head hinges `head_yaw_joint`, `head_pitch_joint`), in 29-DoF or 23-DoF mode.
"""

from __future__ import annotations

from typing import NamedTuple
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from che_lab.core.embodiment import CANONICAL_29DOF_JOINTS, CHE_ROOT, EmbodimentSpec, get_embodiment_spec
from che_lab.core.mjcf_builder import _ensure_g1_base_mjcf

_KINEMATICS_MJMODEL_CACHE: dict[str, mujoco.MjModel] = {}


def _build_kinematics_mj_model(robot_name: str) -> mujoco.MjModel:
    """Compile a mesh-free MuJoCo `MjModel` preserving bit-exact body/joint kinematics with <1MB RAM."""
    spec = get_embodiment_spec(robot_name, dof_mode=29)
    if spec.robot_name in _KINEMATICS_MJMODEL_CACHE:
        return _KINEMATICS_MJMODEL_CACHE[spec.robot_name]

    desc_root = CHE_ROOT / "descriptions" / "robots"
    if spec.robot_name == "g1":
        base_xml = _ensure_g1_base_mjcf(desc_root / "g1", spec)
    else:
        base_xml = desc_root / "x2_ultra" / "x2_ultra.xml"

    tree = ET.parse(base_xml)
    root = tree.getroot()
    # Strip heavy CAD visual/collision meshes & geoms: kinematics depends strictly on bodies & joints
    for tag in ("asset", "sensor", "contact", "equality", "tendon"):
        for el in list(root.findall(tag)):
            root.remove(el)
    worldbody = root.find("worldbody")
    if worldbody is not None:
        for parent in worldbody.iter():
            for child in list(parent):
                if child.tag in ("geom", "light", "site", "camera"):
                    parent.remove(child)
    # Remove default geom/site rules referencing stripped meshes/classes
    for default_el in root.iter("default"):
        for child in list(default_el):
            if child.tag in ("geom", "site"):
                default_el.remove(child)

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    _KINEMATICS_MJMODEL_CACHE[spec.robot_name] = model
    return model


# ---------------------------------------------------------------------------
# Compiler-friendly 3x3 broadcast matrix ops (FP32)
# ---------------------------------------------------------------------------


def mat_mul(A: Tensor, B: Tensor) -> Tensor:
    """Broadcast 3x3 matrix product `A @ B`."""
    return (A.unsqueeze(-1) * B.unsqueeze(-3)).sum(-2)


def mat_t_mul(A: Tensor, B: Tensor) -> Tensor:
    """Broadcast 3x3 transpose matrix product `A^T @ B`."""
    return (A.unsqueeze(-1) * B.unsqueeze(-2)).sum(-3)


def mat_mul_t(A: Tensor, B: Tensor) -> Tensor:
    """Broadcast 3x3 matrix-transpose product `A @ B^T`."""
    return (A.unsqueeze(-2) * B.unsqueeze(-3)).sum(-1)


def mat_vec(R: Tensor, v: Tensor) -> Tensor:
    """Broadcast 3x3 matrix-vector product `R @ v`."""
    return (R * v.unsqueeze(-2)).sum(-1)


def mat_t_vec(R: Tensor, v: Tensor) -> Tensor:
    """Broadcast 3x3 transpose matrix-vector product `R^T @ v`."""
    return (R * v.unsqueeze(-1)).sum(-2)


# ---------------------------------------------------------------------------
# Singularity-free FP32 quaternion / rotation matrix / axis-angle utilities
# ---------------------------------------------------------------------------


def quat_normalize(q: Tensor, eps: float = 1e-12) -> Tensor:
    """Normalize wxyz quaternion."""
    return q / q.norm(dim=-1, keepdim=True).clamp_min(eps)


def quat_conj(q: Tensor) -> Tensor:
    """Quaternion conjugate `(w, -x, -y, -z)`."""
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quat_mul(q1: Tensor, q2: Tensor) -> Tensor:
    """Hamilton product of two wxyz quaternions."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def quat_wxyz_to_rotmat(q: Tensor) -> Tensor:
    """Convert wxyz quaternion `(..., 4)` to rotation matrix `(..., 3, 3)`."""
    q = quat_normalize(q)
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        (
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy - wz),
            2.0 * (xz + wy),
            2.0 * (xy + wz),
            1.0 - 2.0 * (xx + zz),
            2.0 * (yz - wx),
            2.0 * (xz - wy),
            2.0 * (yz + wx),
            1.0 - 2.0 * (xx + yy),
        ),
        dim=-1,
    ).unflatten(-1, (3, 3))


def rotmat_to_quat_wxyz(R: Tensor) -> Tensor:
    """Convert rotation matrix `(..., 3, 3)` to canonical (`w >= 0`) unit wxyz quaternion via Shepperd's method."""
    batch_shape = R.shape[:-2]
    m = R.reshape(-1, 3, 3)
    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]

    trace = m00 + m11 + m22

    s0 = torch.sqrt((trace + 1.0).clamp_min(1e-10)) * 2.0
    q0 = torch.stack((0.25 * s0, (m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0), dim=-1)

    s1 = torch.sqrt((1.0 + m00 - m11 - m22).clamp_min(1e-10)) * 2.0
    q1 = torch.stack(((m21 - m12) / s1, 0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1), dim=-1)

    s2 = torch.sqrt((1.0 + m11 - m00 - m22).clamp_min(1e-10)) * 2.0
    q2 = torch.stack(((m02 - m20) / s2, (m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2), dim=-1)

    s3 = torch.sqrt((1.0 + m22 - m00 - m11).clamp_min(1e-10)) * 2.0
    q3 = torch.stack(((m10 - m01) / s3, (m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3), dim=-1)

    cond0 = trace > 0.0
    cond1 = (m00 > m11) & (m00 > m22)
    cond2 = m11 > m22

    q = torch.where(
        cond0.unsqueeze(-1),
        q0,
        torch.where(cond1.unsqueeze(-1), q1, torch.where(cond2.unsqueeze(-1), q2, q3)),
    )
    sign = torch.where(q[:, :1] < 0.0, -torch.ones_like(q[:, :1]), torch.ones_like(q[:, :1]))
    q = quat_normalize(q * sign)
    return q.reshape(*batch_shape, 4)


def axis_angle_to_quat_wxyz(w: Tensor) -> Tensor:
    """Exponential map from 3D axis-angle vector `(..., 3)` to unit wxyz quaternion `(..., 4)`.

    Uses Taylor expansion for `||w|| < 1e-5` with safe non-zero denominator in the large-angle branch
    so gradients at `w = 0` are strictly finite and exact.
    """
    theta2 = (w * w).sum(dim=-1, keepdim=True)
    small = theta2 < 1e-10  # ||w|| < 1e-5
    theta2_safe = torch.where(small, torch.ones_like(theta2), theta2)
    theta = torch.sqrt(theta2_safe)
    half = 0.5 * theta

    k_small = 0.5 - theta2 / 48.0
    k_large = torch.sin(half) / theta
    k = torch.where(small, k_small, k_large)

    qw_small = 1.0 - theta2 / 8.0
    qw_large = torch.cos(half)
    qw = torch.where(small, qw_small, qw_large)
    return quat_normalize(torch.cat((qw, w * k), dim=-1))


def axis_angle_to_rotmat(w: Tensor) -> Tensor:
    """Differentiable Rodrigues map `so(3) -> SO(3)` with Taylor expansion for `||w|| < 1e-5`."""
    theta2 = (w * w).sum(dim=-1, keepdim=True)
    small = theta2 < 1e-10  # ||w|| < 1e-5
    theta2_safe = torch.where(small, torch.ones_like(theta2), theta2)
    theta = torch.sqrt(theta2_safe)

    a = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    b = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / theta2_safe)

    x, y, z = w.unbind(-1)
    zero = torch.zeros_like(x)
    K = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).unflatten(-1, (3, 3))
    eye = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K)
    return eye + a.unsqueeze(-1) * K + b.unsqueeze(-1) * mat_mul(K, K)


def quat_wxyz_to_axis_angle(q: Tensor) -> Tensor:
    """Smooth shortest-arc logarithmic map from unit wxyz quaternion `(..., 4)` to axis-angle `(..., 3)`."""
    q = quat_normalize(q)
    sign = torch.where(q[..., :1] < 0.0, -torch.ones_like(q[..., :1]), torch.ones_like(q[..., :1]))
    q = q * sign
    qw = q[..., :1].clamp(-1.0, 1.0)
    xyz = q[..., 1:]
    sin_half_sq = (xyz * xyz).sum(dim=-1, keepdim=True)
    small = sin_half_sq < 1e-10
    sin_half_safe = torch.sqrt(torch.where(small, torch.ones_like(sin_half_sq), sin_half_sq))
    half_angle = torch.atan2(sin_half_safe, qw)
    scale = torch.where(small, 2.0 * (1.0 + sin_half_sq / 6.0), 2.0 * half_angle / sin_half_safe)
    return xyz * scale


def rotmat_to_axis_angle(R: Tensor) -> Tensor:
    """Smooth logarithmic map `SO(3) -> so(3)` via Shepperd quaternion conversion."""
    return quat_wxyz_to_axis_angle(rotmat_to_quat_wxyz(R))


def yaw_from_rotmat(R: Tensor) -> Tensor:
    """Extract horizontal heading yaw angle (rad) around world `+Z` from rotation matrix `R`."""
    return torch.atan2(R[..., 1, 0], R[..., 0, 0])


def heading_rotmat(R: Tensor) -> Tensor:
    """Extract pure horizontal yaw rotation matrix `R_z(yaw) in SO(3)` from body rotation matrix `R`."""
    yaw = yaw_from_rotmat(R)
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    z = torch.zeros_like(yaw)
    o = torch.ones_like(yaw)
    return torch.stack((c, -s, z, s, c, z, z, z, o), dim=-1).unflatten(-1, (3, 3))


def rot6d_from_mat(R: Tensor) -> Tensor:
    """Continuous 6D rotation representation: first two columns of `R` flattened (`[col0, col1]`)."""
    return R[..., :, :2].transpose(-1, -2).reshape(*R.shape[:-2], 6)


# ---------------------------------------------------------------------------
# Level-by-level vectorized differentiable MuJoCo-tree FK (Unitree G1 & X2)
# ---------------------------------------------------------------------------


class FKOutput(NamedTuple):
    """Tracked rigid-body world kinematics returned by `DifferentiableMjTreeKinematics`."""

    body_pos_w: Tensor                # (..., K, 3)
    body_rot_w: Tensor                # (..., K, 3, 3)
    body_lin_vel_w: Tensor | None     # (..., K, 3) or None
    body_ang_vel_w: Tensor | None     # (..., K, 3) or None


class DifferentiableMjTreeKinematics(nn.Module):
    """O(depth) level-vectorized differentiable forward kinematics built directly from MuJoCo `MjModel`.

    Handles:
    - Fixed child links (`body_jntnum == 0`, e.g. G1 `head_link`, `rubber_hand`, IMU links);
    - Extra locked non-canonical joints (e.g. Lingxi X2 `head_yaw_joint`, `head_pitch_joint`);
    - Canonical 29-DoF inputs OR active 23-DoF inputs (differentiably expanded via `index_copy`).
    """

    def __init__(
        self,
        robot_name: str = "g1",
        dof_mode: int = 29,
        device: str | torch.device = "cpu",
        mj_model: mujoco.MjModel | None = None,
    ) -> None:
        super().__init__()
        self.spec: EmbodimentSpec = get_embodiment_spec(robot_name, dof_mode=dof_mode)
        self.robot_name: str = self.spec.robot_name
        self.dof_mode: int = self.spec.dof_mode

        if mj_model is None:
            mj_model = _build_kinematics_mj_model(self.robot_name)
        m = mj_model

        root_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.spec.pelvis_body_name)
        if root_bid < 0:
            raise KeyError(f"Root body '{self.spec.pelvis_body_name}' not found in MuJoCo model.")
        if m.body_jntnum[root_bid] < 1 or m.jnt_type[m.body_jntadr[root_bid]] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"Root body '{self.spec.pelvis_body_name}' does not carry a free joint.")

        # Collect all articulated bodies belonging to the floating-base pelvis tree (excludes mocap/world markers)
        bodies: list[int] = [root_bid]
        for b in range(root_bid + 1, m.nbody):
            if int(m.body_rootid[b]) == root_bid:
                bodies.append(b)
        nb = len(bodies)
        self.nb: int = nb
        mj_to_local = {b: i for i, b in enumerate(bodies)}

        self.mj_body_ids: tuple[int, ...] = tuple(bodies)
        self.body_names: tuple[str, ...] = tuple(
            (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}").split("/")[-1]
            for b in bodies
        )
        canonical_map = {jn: i for i, jn in enumerate(CANONICAL_29DOF_JOINTS)}

        parent = np.zeros(nb, dtype=np.int64)
        joint_of_body = np.full(nb, -1, dtype=np.int64)
        axes = np.zeros((nb, 3), dtype=np.float32)
        axes[:, 2] = 1.0  # Safe unit axis placeholder for fixed / locked bodies

        for local_i, b in enumerate(bodies):
            if local_i == 0:
                continue
            p_mj = int(m.body_parentid[b])
            parent[local_i] = mj_to_local[p_mj]
            jnum = int(m.body_jntnum[b])
            if jnum == 0:
                joint_of_body[local_i] = -1
                continue
            if jnum != 1:
                raise ValueError(f"Body '{self.body_names[local_i]}' has unsupported joint count {jnum}.")
            j = int(m.body_jntadr[b])
            if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"Body '{self.body_names[local_i]}' joint is not a hinge.")
            if not np.allclose(m.jnt_pos[j], 0.0, atol=1e-6):
                raise ValueError(f"Hinge on body '{self.body_names[local_i]}' has non-zero local jnt_pos.")
            jname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").split("/")[-1]
            if jname in canonical_map:
                joint_of_body[local_i] = canonical_map[jname]
                axes[local_i] = m.jnt_axis[j].astype(np.float32)
            else:
                # Non-canonical locked hinge (e.g. Lingxi X2 head_yaw_joint / head_pitch_joint) -> locked at 0
                joint_of_body[local_i] = -1

        depth = np.zeros(nb, dtype=np.int64)
        for i in range(1, nb):
            depth[i] = depth[parent[i]] + 1
        self.max_depth: int = int(depth.max())

        # Register per-level topology buffers so `.to(device)` migrates everything automatically
        for d in range(1, self.max_depth + 1):
            ids = np.nonzero(depth == d)[0]
            par = parent[ids]
            jid = joint_of_body[ids]
            has_jnt = (jid >= 0).astype(np.float32)
            jid_safe = np.maximum(jid, 0)
            self.register_buffer(f"_lvl_ids_{d}", torch.tensor(ids, dtype=torch.long))
            self.register_buffer(f"_lvl_par_{d}", torch.tensor(par, dtype=torch.long))
            self.register_buffer(f"_lvl_jid_{d}", torch.tensor(jid_safe, dtype=torch.long))
            self.register_buffer(f"_lvl_has_jnt_{d}", torch.tensor(has_jnt, dtype=torch.float32))

        offset_pos = torch.tensor(np.array([m.body_pos[b] for b in bodies], dtype=np.float32))
        offset_quat = torch.tensor(np.array([m.body_quat[b] for b in bodies], dtype=np.float32))
        self.register_buffer("offset_pos", offset_pos)
        self.register_buffer("offset_rot", quat_wxyz_to_rotmat(offset_quat))
        self.register_buffer("axes", torch.tensor(axes, dtype=torch.float32))
        self.register_buffer("_root_idx_buf", torch.tensor([0], dtype=torch.long))

        # Active <-> canonical 29-DoF buffers
        self.register_buffer(
            "default_joint_pos_29", torch.tensor(self.spec.default_joint_pos_29, dtype=torch.float32)
        )
        self.register_buffer(
            "active_indices_in_29", torch.tensor(self.spec.active_indices_in_29, dtype=torch.long)
        )

        # Tracked key bodies: pelvis + spec.key_body_names
        tracked_names: list[str] = [self.spec.pelvis_body_name]
        for bn in self.spec.key_body_names:
            if bn not in tracked_names:
                tracked_names.append(bn)
        self.tracked_body_names: tuple[str, ...] = tuple(tracked_names)
        tracked_local_ids = [self.body_names.index(n) for n in self.tracked_body_names]
        self.tracked_mj_body_ids: tuple[int, ...] = tuple(self.mj_body_ids[i] for i in tracked_local_ids)
        self.register_buffer("tracked_body_indices", torch.tensor(tracked_local_ids, dtype=torch.long))
        self.num_tracked_bodies: int = len(tracked_local_ids)

        self.to(torch.device(device))

    @property
    def levels(self) -> list[tuple[Tensor, Tensor, Tensor, Tensor]]:
        """Return pre-grouped per-depth index tuples `(ids, parent_ids, jid_safe, has_joint_mask)`."""
        return [
            (
                getattr(self, f"_lvl_ids_{d}"),
                getattr(self, f"_lvl_par_{d}"),
                getattr(self, f"_lvl_jid_{d}"),
                getattr(self, f"_lvl_has_jnt_{d}"),
            )
            for d in range(1, self.max_depth + 1)
        ]

    def expand_q_to_29(self, q: Tensor) -> Tensor:
        """Differentiably expand `(..., dof_mode)` active joint positions to canonical `(..., 29)`."""
        if q.shape[-1] == 29:
            return q
        q_full = self.default_joint_pos_29.to(dtype=q.dtype).expand(*q.shape[:-1], 29).clone()
        return q_full.index_copy(-1, self.active_indices_in_29, q)

    def expand_qd_to_29(self, qd: Tensor) -> Tensor:
        """Differentiably expand `(..., dof_mode)` active joint velocities to canonical `(..., 29)`."""
        if qd.shape[-1] == 29:
            return qd
        qd_full = qd.new_zeros(*qd.shape[:-1], 29)
        return qd_full.index_copy(-1, self.active_indices_in_29, qd)

    def forward(
        self,
        root_pos: Tensor,
        root_rot: Tensor,
        q_29: Tensor,
        root_lin_vel: Tensor | None = None,
        root_ang_vel: Tensor | None = None,
        qd_29: Tensor | None = None,
        return_all_bodies: bool = False,
    ) -> FKOutput:
        """Compute world poses (and optional world velocities) of tracked bodies (`pelvis` + `key_body_names`).

        Args:
            root_pos: `(..., 3)` pelvis world position.
            root_rot: `(..., 3, 3)` pelvis world rotation matrix (or `(..., 4)` wxyz quaternion).
            q_29: `(..., 29)` canonical joint positions (or `(..., 23)` active joints when `dof_mode=23`).
            root_lin_vel: optional `(..., 3)` pelvis world linear velocity.
            root_ang_vel: optional `(..., 3)` pelvis world angular velocity.
            qd_29: optional `(..., 29)` or `(..., 23)` joint velocities.
            return_all_bodies: if True, return all `self.nb` bodies instead of slicing `tracked_body_indices`.
        """
        if root_rot.shape[-1] == 4 and root_rot.ndim == root_pos.ndim:
            root_rot = quat_wxyz_to_rotmat(root_rot)

        q_full = self.expand_q_to_29(q_29)
        batch = root_pos.shape[:-1]
        with_vel = (root_lin_vel is not None) and (root_ang_vel is not None) and (qd_29 is not None)
        qd_full = self.expand_qd_to_29(qd_29) if with_vel else None

        P = root_pos.new_zeros(batch + (self.nb, 3))
        R = root_pos.new_zeros(batch + (self.nb, 3, 3))
        P = P.index_copy(-2, self._root_idx_buf, root_pos.unsqueeze(-2))
        R = R.index_copy(-3, self._root_idx_buf, root_rot.unsqueeze(-3))

        if with_vel:
            V = root_pos.new_zeros(batch + (self.nb, 3))
            W = root_pos.new_zeros(batch + (self.nb, 3))
            V = V.index_copy(-2, self._root_idx_buf, root_lin_vel.unsqueeze(-2))
            W = W.index_copy(-2, self._root_idx_buf, root_ang_vel.unsqueeze(-2))
        else:
            V = None
            W = None

        for d in range(1, self.max_depth + 1):
            ids = getattr(self, f"_lvl_ids_{d}")
            par = getattr(self, f"_lvl_par_{d}")
            jid = getattr(self, f"_lvl_jid_{d}")
            has_jnt = getattr(self, f"_lvl_has_jnt_{d}")

            Rp = R.index_select(-3, par)
            Pp = P.index_select(-2, par)
            qa = q_full.index_select(-1, jid) * has_jnt
            ax = self.axes.index_select(0, ids)
            Rj = axis_angle_to_rotmat(ax * qa.unsqueeze(-1))

            off_r = self.offset_rot.index_select(0, ids)
            off_p = self.offset_pos.index_select(0, ids)
            Rc = mat_mul(mat_mul(Rp, off_r), Rj)
            Pc = Pp + mat_vec(Rp, off_p)

            P = P.index_copy(-2, ids, Pc)
            R = R.index_copy(-3, ids, Rc)

            if with_vel:
                assert V is not None and W is not None and qd_full is not None
                Vp = V.index_select(-2, par)
                Wp = W.index_select(-2, par)
                qda = qd_full.index_select(-1, jid) * has_jnt
                axis_w = mat_vec(Rc, ax)
                Wc = Wp + axis_w * qda.unsqueeze(-1)
                Vc = Vp + torch.cross(Wp, Pc - Pp, dim=-1)
                V = V.index_copy(-2, ids, Vc)
                W = W.index_copy(-2, ids, Wc)

        if return_all_bodies:
            return FKOutput(P, R, V, W)

        idx = self.tracked_body_indices
        return FKOutput(
            body_pos_w=P.index_select(-2, idx),
            body_rot_w=R.index_select(-3, idx),
            body_lin_vel_w=V.index_select(-2, idx) if V is not None else None,
            body_ang_vel_w=W.index_select(-2, idx) if W is not None else None,
        )
