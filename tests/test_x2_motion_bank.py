"""Acceptance checks for the generated X2 reference bank (no IsaacLab required)."""

from pathlib import Path
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/che_lab"))
from che_lab.core.embodiment import get_embodiment_spec

BANK = Path(os.environ.get("CHE_X2_BANK", ROOT / "data/motions/x2_ultra"))


def test_x2_motion_bank():
    spec = get_embodiment_spec("x2")
    files = sorted(BANK.glob("*.npz"))
    assert len(files) >= 16
    commands = []
    transitions = 0
    for file in files:
        a = dict(np.load(file, allow_pickle=False))
        assert a["fps"].item() == 50
        assert list(a["joint_names"]) == list(spec.active_joint_names)
        q = a["joint_pos"]
        assert np.isfinite(q).all()
        assert np.max(abs((q - spec.default_active_pos) / spec.active_action_scale)) <= 6
        assert np.all(q >= spec.joint_lower_29) and np.all(q <= spec.joint_upper_29)
        feet = [list(a["body_names"]).index(s) for s in spec.foot_body_names]
        p = a["body_pos_w"][:, feet]
        np.testing.assert_allclose(p[:, :, 2].min(1), 0.073, atol=0.0001)
        grounded = a["foot_contact"]
        assert grounded.any(1).all()
        for k in (0, 1):
            fixed = grounded[1:, k] & grounded[:-1, k]
            assert np.linalg.norm(np.diff(p[:, k], axis=0)[fixed], axis=1).max() < 1e-5
            assert (grounded[:, k] & ~grounded[:, 1 - k]).sum() > 25
        assert a["support_margin_m"].min() >= 0
        pid = a["posture_id"]
        cmd = a["commands_5d"]
        np.testing.assert_array_equal(pid, cmd[:, 4])
        assert np.all((cmd[pid == 1, 3] >= 0.46) & (cmd[pid == 1, 3] <= 0.52))
        np.testing.assert_allclose(a["root_pos_w"][pid == 1, 2], cmd[pid == 1, 3], atol=1e-5)
        assert np.all((cmd[pid == 1, 0] >= 0.20) & (cmd[pid == 1, 0] <= 0.55))
        assert np.all((abs(cmd[pid == 2, 1]) >= 0.22) & (abs(cmd[pid == 2, 1]) <= 0.42))
        assert np.all(abs(cmd[pid == 0, 1]) <= 0.2)
        # Independent single-support check in the planted foot's frame.
        t, k = np.where(grounded & ~grounded[:, ::-1])
        quat = a["body_quat_w"][:, feet][t, k]
        local = (
            Rotation.from_quat(quat[:, [1, 2, 3, 0]])
            .inv()
            .apply(np.column_stack((a["zmp_xy"][t], np.zeros(len(t)))) - p[t, k])
        )
        assert np.all(abs(local[:, 1]) <= 0.05)
        assert np.all((local[:, 0] >= -0.05) & (local[:, 0] <= 0.11))
        if np.unique(pid).size > 1:
            transitions += 1
        else:
            commands.append(cmd.mean(0))
    assert transitions >= 2
    commands = np.array(commands)
    assert commands[:, 0].min() < -0.15 and commands[:, 0].max() > 0.55
    assert commands[:, 1].min() < -0.25 and commands[:, 1].max() > 0.25
    assert commands[:, 2].min() < -0.3 and commands[:, 2].max() > 0.3
