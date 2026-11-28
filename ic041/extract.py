"""Cross-archive streaming feature extraction (CPU-testable logic; the encoder is injected as a function).

Frames of a scene's two time steps (t-1, t) can lie in different archives (HF ``current_n`` / ``history_n`` are not
log-aligned), so extraction is organised around a frame store, not around archive pairs:
 1. every archive that can hold a log of the windows is streamed exactly once; each needed member (F0/L0/R0 at t and t-1 of
    a window scene) is decoded, cropped and resized to 256x512x3 uint8 and kept in an on-disk store (scratch);
 2. after an archive is verified, every (scene, view) whose two frames are both in the store is encoded (2-frame clip);
 3. scenes with all three views encoded are complete; scenes with a missing frame are counted, not guessed.
Tokens per view are the 128 x 256 pooled tokens after ``image_fc`` (fp16).
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .preprocess import crop_resize, decode_rgb, to_model_input

VIEWS = ("F0", "L0", "R0")


class FrameStore:
    """Append-only raw uint8 store of 256x512x3 frames keyed by metadata path.

    Frames written since the last ``commit()`` are *staged*: invisible to ``get`` / ``has`` and removed by ``rollback()``
    (used for an archive stream that fails verification). ``save_index`` / ``resume`` persist the committed part so a run
    that is restarted in the same session continues from the last committed archive."""

    SHAPE = (256, 512, 3)

    def __init__(self, path: str, resume: bool = False):
        self.path = path
        self.index: Dict[str, int] = {}
        self._staged: Dict[str, int] = {}
        self._n = self.SHAPE[0] * self.SHAPE[1] * self.SHAPE[2]
        if resume and os.path.exists(path) and os.path.exists(path + ".idx.json"):
            import json
            self.index = {k: int(v) for k, v in json.load(open(path + ".idx.json")).items()}
            self._f = open(path, "rb+")
            self._f.truncate(len(self.index) * self._n)
        else:
            self._f = open(path, "wb+")

    def _committed_len(self) -> int:
        return len(self.index) * self._n

    def put(self, key: str, arr: np.ndarray) -> bool:
        """Stage a frame; returns False if the key is already stored (or staged)."""
        if key in self.index or key in self._staged:
            return False
        assert arr.shape == self.SHAPE and arr.dtype == np.uint8
        self._f.seek(0, os.SEEK_END)
        self._staged[key] = self._f.tell() // self._n
        self._f.write(arr.tobytes())
        return True

    def has(self, key: str) -> bool:
        return key in self.index

    def commit(self) -> List[str]:
        """Make the staged frames visible; returns their keys."""
        keys = list(self._staged)
        self.index.update(self._staged)
        self._staged.clear()
        return keys

    def rollback(self) -> int:
        n = len(self._staged)
        self._staged.clear()
        self._f.flush()
        self._f.truncate(self._committed_len())
        return n

    def get(self, key: str) -> np.ndarray:
        self._f.flush()
        self._f.seek(self.index[key] * self._n)
        return np.frombuffer(self._f.read(self._n), dtype=np.uint8).reshape(self.SHAPE)

    def save_index(self) -> None:
        import json
        self._f.flush()
        tmp = self.path + ".idx.json.tmp"
        json.dump(self.index, open(tmp, "w"))
        os.replace(tmp, self.path + ".idx.json")

    def __len__(self):
        return len(self.index)

    def close(self):
        self._f.close()



class WindowEngine:
    """Cross-archive frame matching for one set of scenes (the logs of the windows).

    ``needed`` = every metadata image path some scene uses (F0/L0/R0 at t and t-1). While an archive streams, ``handler``
    decodes, crops and resizes each needed member and stages it in the store. After the archive is verified and committed,
    ``encode_ready`` encodes every (scene, view) whose current and previous frames are now both in the store -- wherever
    in the dataset (current or history archive, earlier or later in the stream) the two frames came from.
    ``tokens`` ([S,3,128,256] fp16, may be a memmap) and ``done`` ([S,3] bool) hold the result."""

    def __init__(self, records: Sequence[dict], store: FrameStore, encode_fn: Callable[[np.ndarray], np.ndarray],
                 tokens: np.ndarray, done: np.ndarray, batch: int = 16,
                 clip_hook: Optional[Callable[[int, int, np.ndarray], None]] = None):
        self.records, self.store, self.encode_fn = records, store, encode_fn
        self.tokens, self.done, self.batch, self.clip_hook = tokens, done, batch, clip_hook
        self.needed = {r[f"path_{v}{sfx}"] for r in records for v in VIEWS for sfx in ("", "_prev")}
        self.waiting = {(i, v) for i in range(len(records)) for v in range(3) if not done[i, v]}

    def handler(self, rp: str, data: bytes) -> None:
        if not self.store.has(rp):
            self.store.put(rp, crop_resize(decode_rgb(data)))

    def ready(self) -> List[Tuple[int, int]]:
        out = []
        for (i, v) in sorted(self.waiting):
            r = self.records[i]
            if self.store.has(r[f"path_{VIEWS[v]}"]) and self.store.has(r[f"path_{VIEWS[v]}_prev"]):
                out.append((i, v))
        return out

    def encode_ready(self) -> int:
        todo = self.ready()
        for s in range(0, len(todo), self.batch):
            chunk = todo[s:s + self.batch]
            clips = []
            for (i, v) in chunk:
                r = self.records[i]
                clips.append(to_model_input(self.store.get(r[f"path_{VIEWS[v]}_prev"]), self.store.get(r[f"path_{VIEWS[v]}"])))
            toks = self.encode_fn(np.stack(clips))
            for (i, v), t, clip in zip(chunk, toks, clips):
                self.tokens[i, v] = np.asarray(t, dtype=np.float16)
                self.done[i, v] = True
                self.waiting.discard((i, v))
                if self.clip_hook is not None:
                    self.clip_hook(i, v, clip)
        return len(todo)

    def complete_mask(self) -> np.ndarray:
        return self.done.all(axis=1)

    def missing_summary(self) -> Dict:
        """Per frame role: how many (scene, view) frames were never found (not guessed)."""
        miss_cur = miss_prev = 0
        for r in self.records:
            for v in VIEWS:
                miss_cur += not self.store.has(r[f"path_{v}"])
                miss_prev += not self.store.has(r[f"path_{v}_prev"])
        return {"missing_current_frames": miss_cur, "missing_previous_frames": miss_prev, "frames_stored": len(self.store),
                "frames_needed": len(self.needed)}
