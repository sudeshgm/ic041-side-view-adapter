import numpy as np
import pytest
from ic041.geometry import yaw_from_quaternion, global_to_relative_se2, wrap_angle
from ic041 import subsets as S


def test_yaw_quaternion():
    for yaw in (-3.0, -1.0, 0.0, 0.7, 2.9):
        q = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
        assert yaw_from_quaternion(q) == pytest.approx(yaw, abs=1e-12)
    try:
        from pyquaternion import Quaternion
    except ImportError:
        return
    q = np.random.default_rng(0).normal(size=4); q /= np.linalg.norm(q)
    assert yaw_from_quaternion(q) == pytest.approx(Quaternion(*q).yaw_pitch_roll[0], abs=1e-12)


def test_relative_pose_forward_left():
    origin = (10.0, 5.0, np.pi / 2)  # facing +y in global
    poses = [(10.0, 15.0, np.pi / 2), (5.0, 5.0, np.pi)]  # 10 m ahead; 5 m to the left (global -x) with heading +90 deg
    r = global_to_relative_se2(origin, poses)
    assert r[0] == pytest.approx([10.0, 0.0, 0.0], abs=1e-9)  # x forward
    assert r[1][:2] == pytest.approx([0.0, 5.0], abs=1e-9)  # y left
    assert r[1][2] == pytest.approx(np.pi / 2, abs=1e-9)


def test_wrap():
    assert wrap_angle(3 * np.pi / 2) == pytest.approx(-np.pi / 2)


def _fut(x, y, psi_deg):
    f = np.zeros((1, 8, 3)); f[0, -1] = (x, y, np.radians(psi_deg)); return f


def test_labels():
    assert S.label_scenes(_fut(20, 8, 90))[0] == "TURN"
    assert S.label_scenes(_fut(20, -8, -45))[0] == "TURN"
    assert S.label_scenes(_fut(40, 3.5, 2))[0] == "LCM"
    assert S.label_scenes(_fut(40, -2.0, -4.9))[0] == "LCM"
    assert S.label_scenes(_fut(40, 3.5, 6))[0] == "OTHER"   # gentle curve is not a lane change
    assert S.label_scenes(_fut(10, 3.5, 1))[0] == "OTHER"   # too short in x
    assert S.label_scenes(_fut(40, 1.9, 1))[0] == "OTHER"   # too little lateral offset
    assert S.label_scenes(_fut(40, 0, 0))[0] == "OTHER"


def test_hash_selection_deterministic_and_disjoint():
    recs = [{"token": f"t{i:05d}", "log_name": f"log{i % 37}"} for i in range(5000)]
    tr1, va1 = S.select_train_val(recs, 1000, 200)
    tr2, va2 = S.select_train_val(list(reversed(recs)), 1000, 200)
    assert [r["token"] for r in tr1] == [r["token"] for r in tr2]
    assert [r["token"] for r in va1] == [r["token"] for r in va2]
    assert len(tr1) == 1000 and len(va1) == 200
    assert not ({r["log_name"] for r in tr1} & {r["log_name"] for r in va1})
    assert all(S.sha256_int(r["log_name"]) % 10 != 0 for r in tr1)
    assert all(S.sha256_int(r["log_name"]) % 10 == 0 for r in va1)
    keys = [S.token_sort_key(r["token"]) for r in tr1]
    assert keys == sorted(keys)
