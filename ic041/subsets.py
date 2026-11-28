"""Scene-subset rules of the pre-registration (sections 5 and 6): ground-truth kinematic labels and
hash-based train/validation selection. Only metadata is used."""
from __future__ import annotations

import hashlib
from typing import Dict, Iterable, List, Sequence

import numpy as np

# Section 6 thresholds (draft; may change only before freezing, from metadata counts only).
TURN_PSI_DEG = 30.0
LCM_PSI_DEG = 5.0
LCM_Y_M = 2.0
LCM_X_M = 15.0
HASH_SALT = "ic041"
VAL_MOD = 10  # logs with sha256(log_name) % 10 == 0 are validation logs
TRAIN_N = 20_000
VAL_N = 2_000


def kinematics(future: np.ndarray) -> Dict[str, np.ndarray]:
    """From future ego poses (N, 8, 3) in the current ego frame: heading change (deg), lateral y, longitudinal x
    of the 8th pose (t + 4 s)."""
    f = np.asarray(future, dtype=np.float64)
    last = f[:, -1, :]
    return {"x": last[:, 0], "y": last[:, 1], "psi_deg": np.degrees(last[:, 2])}


def label_scenes(
    future: np.ndarray,
    turn_psi_deg: float = TURN_PSI_DEG,
    lcm_psi_deg: float = LCM_PSI_DEG,
    lcm_y: float = LCM_Y_M,
    lcm_x: float = LCM_X_M,
) -> np.ndarray:
    """Return an array of labels 'TURN', 'LCM' or 'OTHER' (str) per scene."""
    k = kinematics(future)
    apsi = np.abs(k["psi_deg"])
    turn = apsi >= turn_psi_deg
    lcm = (apsi < lcm_psi_deg) & (np.abs(k["y"]) >= lcm_y) & (k["x"] >= lcm_x)
    out = np.full(len(apsi), "OTHER", dtype="<U5")
    out[lcm] = "LCM"
    out[turn] = "TURN"  # disjoint by construction (|psi| >= 30 vs < 5)
    return out


def sha256_int(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16)


def token_sort_key(token: str) -> str:
    """Sort key of a scene token: hex SHA-256 of token + salt."""
    return hashlib.sha256((token + HASH_SALT).encode("utf-8")).hexdigest()


def is_val_log(log_name: str) -> bool:
    return sha256_int(log_name) % VAL_MOD == 0


def select_train_val(records: Sequence[dict], train_n: int = TRAIN_N, val_n: int = VAL_N):
    """Pre-registration section 5: sort by SHA-256(token+'ic041'); validation logs are those with
    SHA-256(log) mod 10 == 0. Returns (train_records, val_records)."""
    srt = sorted(records, key=lambda r: token_sort_key(r["token"]))
    train = [r for r in srt if not is_val_log(r["log_name"])][:train_n]
    val = [r for r in srt if is_val_log(r["log_name"])][:val_n]
    return train, val
