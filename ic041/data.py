"""Cached-feature shards (written by gpu_jobs/extract_features_train.md) and the shuffled-view partner rule (A4)."""
from __future__ import annotations

import glob
import hashlib
from typing import Dict, List, Sequence

import numpy as np
import torch

SHARD_KEYS = ("tokens", "status", "gt", "front_traj", "ego_pose", "token", "log_name", "map_location")


def load_shards(pattern: str, max_scenes: int | None = None) -> Dict[str, np.ndarray]:
    """Concatenate shards matching ``pattern`` (sorted). ``tokens`` stays fp16 (N, 3, 128, 256), order F0, L0, R0."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    parts: Dict[str, List[np.ndarray]] = {k: [] for k in SHARD_KEYS}
    n = 0
    for f in files:
        z = np.load(f, allow_pickle=False)
        for k in SHARD_KEYS:
            parts[k].append(z[k])
        n += len(z["status"])
        if max_scenes is not None and n >= max_scenes:
            break
    out = {k: np.concatenate(v) for k, v in parts.items()}
    if max_scenes is not None:
        out = {k: v[:max_scenes] for k, v in out.items()}
    return out


def driving_command_index(status: np.ndarray) -> np.ndarray:
    """Index of the driving command (first four status entries are the one-hot [left, straight, right, unknown])."""
    return np.argmax(status[:, :4], axis=1)


def shuffled_partner(log_names: Sequence[str], command: np.ndarray, seed: int) -> np.ndarray:
    """Fixed permutation per seed (A4): for each sample i a partner j from a *different log* with the *same driving
    command*. If no such j exists for i, the nearest-available different-log sample (any command) is used and
    ``fallback`` count is reported by :func:`partner_report`. Deterministic given inputs and seed."""
    n = len(log_names)
    rng = np.random.default_rng(seed)
    logs = np.asarray(log_names)
    partner = np.empty(n, dtype=np.int64)
    by_cmd: Dict[int, np.ndarray] = {int(c): np.flatnonzero(command == c) for c in np.unique(command)}
    for i in range(n):
        pool = by_cmd[int(command[i])]
        for _ in range(50):  # rejection sampling over the same-command pool
            j = int(pool[rng.integers(len(pool))])
            if logs[j] != logs[i]:
                partner[i] = j
                break
        else:
            cand = np.flatnonzero((logs != logs[i]) & (command == command[i]))
            if len(cand):
                partner[i] = int(cand[rng.integers(len(cand))])
            else:  # fallback: any different log
                cand = np.flatnonzero(logs != logs[i])
                partner[i] = int(cand[rng.integers(len(cand))])
    return partner


def partner_report(log_names: Sequence[str], command: np.ndarray, partner: np.ndarray) -> Dict[str, float]:
    logs = np.asarray(log_names)
    return {
        "frac_same_log": float(np.mean(logs[partner] == logs)),
        "frac_same_command": float(np.mean(command[partner] == command)),
        "frac_self": float(np.mean(partner == np.arange(len(partner)))),
    }


def file_sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def select_by_tokens(data: Dict[str, np.ndarray], tokens: Sequence[str]) -> Dict[str, np.ndarray]:
    """Rows of ``data`` for the given scene tokens, in the order of ``tokens`` (KeyError if a token is missing)."""
    pos = {t: i for i, t in enumerate(data["token"].tolist())}
    idx = np.array([pos[t] for t in tokens], dtype=np.int64)
    return {k: v[idx] for k, v in data.items()}


def write_shards(data: Dict[str, np.ndarray], prefix: str, per_shard: int = 1000) -> List[str]:
    """Write ``prefix_00.npz`` ... with up to ``per_shard`` scenes each; returns the file names."""
    out = []
    n = len(data["status"])
    for s in range(0, n, per_shard):
        fn = f"{prefix}_{s // per_shard:02d}.npz"
        np.savez(fn, **{k: v[s:s + per_shard] for k, v in data.items()})
        out.append(fn)
    return out
