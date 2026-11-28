"""Metadata-only scene enumeration from OpenScene per-log pickles (no images are read).

Mirrors ``navsim.common.dataloader.filter_scenes`` at NAVSIM commit 0a380a9 with
``num_history_frames=4, num_future_frames=10, frame_interval=1, has_route=True``:
every frame that has 13 following frames starts a window of 14 frames; the scene token is the token of
window frame index 3 (the "current" frame). The previous frame is window index 2.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

import numpy as np

from .geometry import global_to_relative_se2, yaw_from_quaternion

NUM_HISTORY = 4
NUM_FUTURE = 10
NUM_FRAMES = NUM_HISTORY + NUM_FUTURE
CUR = NUM_HISTORY - 1  # index of the current frame in a window
PREV = CUR - 1
NUM_POSES = 8  # 4 s at 0.5 s


def frame_global_pose(frame: dict) -> np.ndarray:
    t = frame["ego2global_translation"]
    return np.array([t[0], t[1], yaw_from_quaternion(frame["ego2global_rotation"])], dtype=np.float64)


def window_record(window: Sequence[dict]) -> dict:
    """Build the metadata record of one 14-frame window."""
    cur, prev = window[CUR], window[PREV]
    glob = np.stack([frame_global_pose(window[i]) for i in range(CUR, CUR + NUM_POSES + 1)])
    future = global_to_relative_se2(glob[0], glob[1:])  # (8, 3) in the current ego frame
    dyn = np.asarray(cur["ego_dynamic_state"], dtype=np.float32)
    return {
        "token": cur["token"],
        "log_name": cur["log_name"],
        "map_location": cur["map_location"],
        "timestamp": int(cur["timestamp"]),
        "driving_command": np.asarray(cur["driving_command"], dtype=np.int64),
        "status": np.concatenate([np.asarray(cur["driving_command"], dtype=np.float32), dyn[:2], dyn[2:4]]),
        "ego_pose_global": glob[0],
        "future": future.astype(np.float32),
        "prev_token": prev["token"],
        "path_F0": cur["cams"]["CAM_F0"]["data_path"],
        "path_L0": cur["cams"]["CAM_L0"]["data_path"],
        "path_R0": cur["cams"]["CAM_R0"]["data_path"],
        "path_F0_prev": prev["cams"]["CAM_F0"]["data_path"],
        "path_L0_prev": prev["cams"]["CAM_L0"]["data_path"],
        "path_R0_prev": prev["cams"]["CAM_R0"]["data_path"],
    }


def iter_log_scenes(frames: List[dict], tokens: Optional[set] = None) -> Iterator[dict]:
    """Yield scene records of one log (a list of frame dicts), applying the NAVSIM filter rules."""
    for i in range(len(frames)):
        window = frames[i : i + NUM_FRAMES]
        if len(window) < NUM_FRAMES:
            continue
        if len(window[CUR]["roadblock_ids"]) == 0:  # has_route
            continue
        if tokens is not None and window[CUR]["token"] not in tokens:
            continue
        yield window_record(window)


def load_log(path: Path) -> List[dict]:
    with open(path, "rb") as f:
        return pickle.load(f)


def iter_scenes(
    log_dir: Path,
    log_names: Optional[Iterable[str]] = None,
    tokens: Optional[Iterable[str]] = None,
) -> Iterator[dict]:
    """Iterate scene records over per-log pickles in ``log_dir`` (sorted by file name)."""
    log_set = set(log_names) if log_names is not None else None
    tok_set = set(tokens) if tokens is not None else None
    for p in sorted(Path(log_dir).glob("*.pkl")):
        if log_set is not None and p.stem not in log_set:
            continue
        yield from iter_log_scenes(load_log(p), tok_set)
