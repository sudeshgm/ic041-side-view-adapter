"""Job-1 checks C1 (end to end vs cached), C2 (token health) and C3 (counts)."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch

from .stepchecks import token_stats
from .train import normalize_device

C1_TOL_M = 1e-2


@torch.no_grad()
def c1_end_to_end(upstream_model, core, clips: np.ndarray, tokens_f0: np.ndarray, status: np.ndarray, device="cpu",
                  tol_m: float = C1_TOL_M, chunk: int = 8) -> Dict:
    """C1. ``upstream_model``: the released ``DriveJEPAModel`` (encoder fp32) fed raw preprocessed clips
    ``(N, 3, 2, 256, 512)`` in [0, 1] (previous, current). ``core``: the replica planner fed the cached fp16 F0 tokens.
    Pass iff max |x|,|y| difference <= 1e-2 m and every output is finite (heading difference is reported, in rad)."""
    device = normalize_device(device)
    st = torch.from_numpy(np.asarray(status, dtype=np.float32)).to(device)
    clips_t = torch.from_numpy(np.asarray(clips, dtype=np.float32))
    ref = torch.cat([upstream_model(clips_t[i:i + chunk].to(device), st[i:i + chunk])["trajectory"].float().cpu()
                     for i in range(0, len(clips_t), chunk)])
    mine = core(torch.from_numpy(np.asarray(tokens_f0)).float().to(device), st).float().cpu()
    d = (ref - mine).abs()
    res = {"n_scenes": int(len(clips)), "max_abs_diff_xy_m": float(d[..., :2].max()), "max_abs_diff_heading_rad": float(d[..., 2].max()),
           "mean_abs_diff_xy_m": float(d[..., :2].mean()), "finite": bool(torch.isfinite(ref).all() and torch.isfinite(mine).all()),
           "tolerance_m": tol_m}
    res["pass"] = bool(res["finite"] and res["max_abs_diff_xy_m"] <= tol_m)
    return res


def c2_token_health(tokens: np.ndarray, max_scenes: int = 2000) -> Dict:
    """C2 on up to ``max_scenes`` scenes of (N, 3, 128, 256): same statistics and S1-S5 criteria as Step 0 item 4."""
    return token_stats(tokens[:max_scenes])


def c3_counts(manifest_train: Sequence[dict], manifest_val: Sequence[dict], dropped: Dict[int, int]) -> Dict:
    def c(rs):
        return {"scenes": len(rs), "logs": len({r["log_name"] for r in rs}), "map_locations": sorted({r["map_location"] for r in rs}),
                "timestamp_min": min((int(r["timestamp"]) for r in rs), default=None),
                "timestamp_max": max((int(r["timestamp"]) for r in rs), default=None)}
    return {"train": c(manifest_train), "val": c(manifest_val), "dropped_scenes": dropped,
            "train_val_log_overlap": len({r["log_name"] for r in manifest_train} & {r["log_name"] for r in manifest_val})}
