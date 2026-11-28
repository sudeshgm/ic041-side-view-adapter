"""SE(2) helpers that reproduce NAVSIM / nuPlan conventions without needing either package.

Conventions (as in NAVSIM): poses are (x, y, heading); in the ego frame x points forward and y points left.
Heading is the yaw angle of the ego2global quaternion (w, x, y, z).
"""
from __future__ import annotations

import numpy as np


def yaw_from_quaternion(q) -> float:
    """Yaw (rotation about z) of a unit quaternion given as (w, x, y, z).

    Equals ``pyquaternion.Quaternion(*q).yaw_pitch_roll[0]`` for unit quaternions.
    """
    w, x, y, z = (float(v) for v in q)
    return float(np.arctan2(2.0 * (w * z + x * y), w * w + x * x - y * y - z * z))


def wrap_angle(a):
    """Wrap angle(s) to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def global_to_relative_se2(origin, poses) -> np.ndarray:
    """Express ``poses`` (N, 3) in the frame of ``origin`` (x, y, heading).

    Same arithmetic as nuPlan's ``convert_absolute_to_relative_se2_array``.
    """
    origin = np.asarray(origin, dtype=np.float64)
    poses = np.asarray(poses, dtype=np.float64).reshape(-1, 3)
    d = poses - origin[None, :]
    c, s = np.cos(origin[2]), np.sin(origin[2])
    out = np.empty_like(d)
    out[:, 0] = d[:, 0] * c + d[:, 1] * s
    out[:, 1] = -d[:, 0] * s + d[:, 1] * c
    out[:, 2] = wrap_angle(d[:, 2])
    return out
