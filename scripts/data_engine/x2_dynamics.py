"""Offline X2 reference fitting using the training URDF. No IsaacLab required."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.linalg import solve_banded
from scipy.spatial.transform import Rotation

DT = 0.02


def gradient(x):
    return np.gradient(x, DT, axis=0)


def rotated(r, x):
    return (r @ x[..., None])[..., 0]


class X2Dynamics:
    def __init__(self, spec, urdf: Path):
        self.spec = spec
        robot = ET.parse(urdf).getroot()
        # Flat foot contact surface from the actual collision spheres.
        soles = []
        for name in spec.foot_body_names:
            spheres = robot.findall(f"link[@name='{name}']/collision")
            points = np.array([np.fromstring(c.find("origin").get("xyz"), sep=" ") for c in spheres])
            points[:, 2] -= [float(c.find("geometry/sphere").get("radius")) for c in spheres]
            soles.append(points)
        self.soles = np.array(soles)
        self.height = -self.soles[:, :, 2].min()
        # Keep inertia, strip meshes, add a floating base. No fictitious floor force.
        for link in robot.findall("link"):
            for node in link.findall("visual") + link.findall("collision"):
                link.remove(node)
        robot.insert(0, ET.Element("link", name="world"))
        joint = ET.SubElement(robot, "joint", name="base", type="floating")
        ET.SubElement(joint, "parent", link="world")
        ET.SubElement(joint, "child", link=spec.pelvis_body_name)
        m = self.m = mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
        self.d = mj.MjData(m)
        js = [m.joint(name) for name in spec.canonical_joint_names]
        self.addr = np.array([j.qposadr[0] for j in js])
        m.dof_armature[self.addr - 1] = spec.armature_29
        self.foot_ids = [m.body(n).id for n in spec.foot_body_names]
        self.vel_limit = np.array(
            [
                float(robot.find(f"joint[@name='{name}']/limit").get("velocity"))
                for name in spec.canonical_joint_names
            ]
        )
        # Two 6R legs, identity joint origins and no local hinge offsets on X2.
        ids = [j.id for j in js[:12]]
        bodies = m.jnt_bodyid[ids]
        if not (np.allclose(m.jnt_pos[ids], 0) and np.allclose(m.body_quat[bodies], [1, 0, 0, 0])):
            raise ValueError("Unexpected X2 leg frames")
        self.offset = m.body_pos[bodies].reshape(2, 6, 3)
        self.axis = m.jnt_axis[ids].reshape(2, 6, 3)

    def solve_legs(self, q, target, orientation, max_iters):
        """Batched Newton IK. Both feet have full 6D targets, including in swing."""
        n = len(q)
        angles = q[:, self.addr[:12]].reshape(n, 2, 6)
        base = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_matrix()
        for _ in range(max_iters):
            p = q[:, None, :3]
            r = base[:, None]
            positions, axes = [], []
            local = Rotation.from_rotvec((angles[..., None] * self.axis).reshape(-1, 3))
            matrices = local.as_matrix().reshape(n, 2, 6, 3, 3)
            for k in range(6):
                p = p + rotated(r, self.offset[:, k])
                positions.append(p)
                axes.append(rotated(r, self.axis[:, k]))
                r = r @ matrices[:, :, k]
            diff = orientation @ r.swapaxes(-1, -2)
            omega = Rotation.from_matrix(diff.reshape(-1, 3, 3)).as_rotvec().reshape(n, 2, 3)
            err = np.concatenate([target - p, omega], axis=2)
            if np.max(abs(err)) < 1e-9:
                break
            axis = np.stack(axes, axis=2)
            dp = np.cross(axis, p[:, :, None] - np.stack(positions, axis=2))
            J = np.concatenate([dp, axis], axis=3).swapaxes(-1, -2)
            dq = np.linalg.solve(J, err[..., None])[..., 0]
            angles += dq.clip(-0.28, 0.28)
            angles[:, :, 3] = angles[:, :, 3].clip(0.06, 2.3)
        q[:, self.addr[:12]] = angles.reshape(n, 12)
        return abs(err).max()

    def joint_load(self, base_force, rot, zmp, contacts, centers):
        """Approximate a level-ground load split. Distribute yaw moment by vertical load."""
        m, d = self.m, self.d
        line = centers[1] - centers[0]
        right = np.clip((zmp - centers[0]) @ line / (line @ line), 0, 1)
        if not contacts.all():
            right = float(contacts[1])
        shift = zmp - centers[0] - right * line
        torque = rot.apply(base_force[3:6]) + np.cross(d.qpos[:3] - zmp, base_force[:3])
        external = np.zeros(m.nv)
        for foot, point, share in zip(self.foot_ids, centers + shift, [1 - right, right]):
            if share > 0:
                mj.mj_applyFT(m, d, share * base_force[:3], share * torque, point, foot, external)
        return (base_force - external)[self.addr - 1]

    def dynamics(self, q, contacts=None):
        """Use the full articulated inertias to recover the required ground wrench."""
        m, d = self.m, self.d
        rot = Rotation.from_quat(q[:, [4, 5, 6, 3]])
        w = (rot[:-1].inv() * rot[1:]).as_rotvec() / DT
        v = gradient(q[:, 1:])
        v[:, :3] = gradient(q[:, :3])
        v[:, 3:6] = np.vstack((w[0], (w[1:] + w[:-1]) * 0.5, w[-1]))
        acc = gradient(v)
        force = np.empty((len(q), m.nv))
        save = contacts is not None
        if save:
            loads = np.empty((len(q), 29))
            pos = np.empty((len(q), m.nbody - 1, 3))
            quat = np.empty((len(q), m.nbody - 1, 4))
        for i in range(len(q)):
            d.qpos[:] = q[i]
            d.qvel[:] = v[i]
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            mj.mj_comVel(m, d)
            d.qacc[:] = acc[i]
            mj.mj_rne(m, d, 1, force[i])
            if save:
                pos[i], quat[i] = d.xpos[1:], d.xquat[1:]
                moment = rot[i].apply(force[i, 3:6]) + np.cross(q[i, :3], force[i, :3])
                z = np.array([-moment[1], moment[0], 0.0]) / force[i, 2]
                centers = d.xpos[self.foot_ids] + d.xmat[self.foot_ids].reshape(2, 3, 3) @ [
                    0.025,
                    0,
                    -self.height,
                ]
                # mj_applyFT needs the current world-space joint axes and subtree CoMs.
                loads[i] = self.joint_load(force[i], rot[i], z, contacts[i], centers)
        moment = rot.apply(force[:, 3:6]) + np.cross(q[:, :3], force[:, :3])
        zmp = moment[:, [1, 0]] * [-1, 1] / force[:, 2:3]
        if save:
            targets = (
                q[:, self.addr]
                + (loads + self.spec.damping_29 * v[:, self.addr - 1]) / self.spec.stiffness_29
            )
            pd = (targets - self.spec.default_active_pos) / self.spec.active_action_scale
            return zmp, force[:, :3], pos, quat, loads, pd
        return zmp

    def fit(self, q, target, orientation, pressure):
        """Iteratively shift pelvis XY, solving IK again after every correction.

        The inverted pendulum operator approximates the sensitivity of pressure
        to a horizontal shift. The residual always uses full inverse dynamics.
        Extra gait cycles at each end keep boundary errors out of the saved clip.
        """
        a = 0.65 / (9.81 * DT**2)
        band = np.tile(np.array([-a, 1 + 2 * a, -a])[:, None], (1, len(q)))
        band[1, [0, -1]] -= a
        for iteration in range(8):
            err = self.solve_legs(q, target, orientation, 12 if iteration == 0 else 6)
            delta = pressure - self.dynamics(q)
            if np.max(abs(delta[50:-50])) < 0.002:
                break
            if iteration < 7:
                q[:, :2] += solve_banded((1, 1), band, delta).clip(-0.03, 0.03)
        return err, np.max(abs(delta[50:-50]))
