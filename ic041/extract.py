"""Pair-wise streaming feature extraction (CPU-testable logic; the encoder is injected as a function).

For one (history, current) archive pair:
 1. stream the history archive once, keeping only the t-1 frames (F0/L0/R0) of candidate scenes as 256x512x3 uint8
    in a raw on-disk store (temporary, deleted by the caller);
 2. stream the current archive once; every needed t frame is encoded immediately together with its stored t-1 frame
    (the two frames form the 2-frame clip), so no current frames are stored;
 3. scenes with all three views encoded are returned; scenes with a missing frame are counted, not guessed.
Tokens per view are the 128 x 256 pooled tokens after ``image_fc`` (fp16).
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .archive import scan
from .preprocess import crop_resize, decode_rgb, to_model_input

VIEWS = ("F0", "L0", "R0")


class FrameStore:
    """Append-only raw uint8 store of 256x512x3 frames keyed by metadata path."""

    SHAPE = (256, 512, 3)

    def __init__(self, path: str):
        self.path = path
        self.index: Dict[str, int] = {}
        self._f = open(path, "wb+")
        self._n = self.SHAPE[0] * self.SHAPE[1] * self.SHAPE[2]

    def put(self, key: str, arr: np.ndarray) -> None:
        if key in self.index:
            return
        assert arr.shape == self.SHAPE and arr.dtype == np.uint8
        self._f.seek(0, os.SEEK_END)
        self.index[key] = self._f.tell() // self._n
        self._f.write(arr.tobytes())

    def get(self, key: str) -> np.ndarray:
        self._f.flush()
        self._f.seek(self.index[key] * self._n)
        return np.frombuffer(self._f.read(self._n), dtype=np.uint8).reshape(self.SHAPE)

    def __len__(self):
        return len(self.index)

    def close(self):
        self._f.close()


def _prev_paths(records: Sequence[dict]) -> set:
    return {r[f"path_{v}_prev"] for r in records for v in VIEWS}


def store_history(fileobj, records: Sequence[dict], store: FrameStore, max_bytes: Optional[int] = None) -> Dict:
    need = _prev_paths(records)

    def handler(rp: str, data: bytes):
        store.put(rp, crop_resize(decode_rgb(data)))

    inv = scan(fileobj, need, handler)
    inv["n_prev_needed"], inv["n_prev_stored"] = len(need), len(store)
    return inv


def encode_current(fileobj, records: Sequence[dict], store: FrameStore,
                   encode_fn: Callable[[np.ndarray], np.ndarray], batch: int = 16,
                   clip_hook: Optional[Callable[[int, int, np.ndarray], None]] = None) -> Tuple[Dict[Tuple[int, int], np.ndarray], Dict]:
    """Stream the current archive; returns ({(scene_idx, view_idx): tokens[128,256] fp16}, inventory)."""
    by_path: Dict[str, List[Tuple[int, int]]] = {}
    for i, r in enumerate(records):
        for v, name in enumerate(VIEWS):
            if r[f"path_{name}_prev"] in store.index:
                by_path.setdefault(r[f"path_{name}"], []).append((i, v))
    out: Dict[Tuple[int, int], np.ndarray] = {}
    pend_keys: List[Tuple[int, int]] = []
    pend_clips: List[np.ndarray] = []

    def flush():
        if not pend_clips:
            return
        toks = encode_fn(np.stack(pend_clips))  # (B, 128, 256)
        for k, t in zip(pend_keys, toks):
            out[k] = np.asarray(t, dtype=np.float16)
        pend_keys.clear(); pend_clips.clear()

    def handler(rp: str, data: bytes):
        cur = crop_resize(decode_rgb(data))
        for (i, v) in by_path[rp]:
            prev = store.get(records[i][f"path_{VIEWS[v]}_prev"])
            clip = to_model_input(prev, cur)
            if clip_hook is not None:
                clip_hook(i, v, clip)
            pend_keys.append((i, v)); pend_clips.append(clip)
            if len(pend_clips) >= batch:
                flush()

    inv = scan(fileobj, set(by_path), handler)
    flush()
    inv["n_cur_needed"] = len(by_path)
    return out, inv


def assemble(records: Sequence[dict], tokens: Dict[Tuple[int, int], np.ndarray]):
    """Scenes with all three views -> (indices, tokens [N,3,128,256] fp16)."""
    idx = [i for i in range(len(records)) if all((i, v) in tokens for v in range(3))]
    arr = np.stack([np.stack([tokens[(i, v)] for v in range(3)]) for i in idx]) if idx else np.zeros((0, 3, 128, 256), np.float16)
    return idx, arr
