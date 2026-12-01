"""V0 identity and V2 A0-reproduction checks (PREREG.md section 8).

V0: A2 and A3 with g = 0 reproduce A0's trajectories (max abs difference < 1e-5
in fp32) on 256 random scenes. V2: A0's PDMS on full navtest is within 1.0 of
the published 89.0 (Drive-JEPA, arXiv:2601.22032 v2, Tables 1 and 2,
perception-free ViT-L).

These functions are CPU-testable on in-memory tensors and an injected scorer.
They do not load per-scene features from disk and they do not stream the
scoring assets (metric_cache + maps, 4,153,507,771 B). The honest run of
either check on the real navtest features and official PDM scorer is Job 3
on the extract-and-score host, which stops before any trained arm if V0 or
V2 fails. A partial or subset V2 is refused (V2 is defined on all 12,146
navtest scenes). A0 is the untrained frozen baseline; its PDMS is allowed
after the freeze. No trained-arm metric is computed here.
"""
from __future__ import annotations

import hashlib
from typing import Callable, Dict, Mapping, Optional, Sequence

import numpy as np
import torch

from .adapter import PlannerWithAdapter, ZeroGatedSideAdapter
from .planner import PlannerCore
from .train import TrainConfig, _FrontOnly, normalize_device, predict

V0_N_SCENES = 256
V0_MAX_ABS_DIFF = 1e-5
V0_SAMPLE_SEED = 0
V2_PUBLISHED_PDMS = 89.0
V2_TOLERANCE = 1.0
V2_N_SCENES = 12_146
TOKEN_SALT = "ic041"


def token_sort_key(token: str) -> str:
    return hashlib.sha256((str(token) + TOKEN_SALT).encode()).hexdigest()


def select_v0_indices(tokens: Sequence[str], n: int = V0_N_SCENES, seed: int = V0_SAMPLE_SEED) -> np.ndarray:
    """256 scenes drawn without replacement after sorting by SHA-256(token + \"ic041\")."""
    tokens = [str(t) for t in tokens]
    if len(tokens) < n:
        raise ValueError(f"V0 needs {n} scenes, got {len(tokens)}")
    order = np.argsort([token_sort_key(t) for t in tokens], kind="stable")
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(len(order), size=n, replace=False))
    return order[pick].astype(np.int64)


def v0_report(traj_a0: np.ndarray, traj_a2: np.ndarray, traj_a3: np.ndarray,
              tokens: Optional[Sequence[str]] = None,
              max_abs: float = V0_MAX_ABS_DIFF, expected_scenes: int = V0_N_SCENES) -> Dict:
    """Compare A2/A3 (g = 0) trajectories to A0. Arrays are (N, 8, 3) float32."""
    a0 = np.asarray(traj_a0, dtype=np.float32)
    a2 = np.asarray(traj_a2, dtype=np.float32)
    a3 = np.asarray(traj_a3, dtype=np.float32)
    out: Dict = {
        "n_scenes": int(a0.shape[0]),
        "expected_scenes": int(expected_scenes),
        "max_abs_diff_a2": None,
        "max_abs_diff_a3": None,
        "tolerance": float(max_abs),
        "tokens": list(tokens) if tokens is not None else None,
        "pass": False,
        "reason": None,
    }
    if a0.shape != a2.shape or a0.shape != a3.shape:
        out["reason"] = f"trajectory shapes differ: A0 {a0.shape}, A2 {a2.shape}, A3 {a3.shape}"
        return out
    if a0.shape[0] != expected_scenes:
        out["reason"] = f"V0 is defined on {expected_scenes} scenes, got {a0.shape[0]}"
        return out
    d2 = float(np.max(np.abs(a2 - a0)))
    d3 = float(np.max(np.abs(a3 - a0)))
    out["max_abs_diff_a2"] = d2
    out["max_abs_diff_a3"] = d3
    if not (np.isfinite(a0).all() and np.isfinite(a2).all() and np.isfinite(a3).all()):
        out["reason"] = "non-finite trajectory value"
        return out
    if d2 < max_abs and d3 < max_abs:
        out["pass"] = True
        out["reason"] = "ok"
    else:
        out["reason"] = f"max abs difference A2={d2}, A3={d3} exceeds {max_abs}"
    return out


@torch.no_grad()
def run_v0(core: PlannerCore, data: Mapping[str, np.ndarray], *,
           n_scenes: int = V0_N_SCENES, seed: int = V0_SAMPLE_SEED,
           device="cpu", batch_size: int = 64) -> Dict:
    """Build untrained A0 / A2 / A3 (gate at 0) and compare trajectories on 256 random scenes."""
    tokens = [str(t) for t in np.asarray(data["token"]).tolist()]
    idx = select_v0_indices(tokens, n=n_scenes, seed=seed)
    subset = {k: np.asarray(v)[idx] for k, v in data.items()}
    core = core.eval()
    device = normalize_device(device)
    d = core._query_embedding.weight.shape[1]
    cfg0 = TrainConfig(arm="A0", device=device)
    a0 = _FrontOnly(core)
    a2 = PlannerWithAdapter(core, ZeroGatedSideAdapter(k=8, d=d, pooling="attn")).eval()
    a3 = PlannerWithAdapter(core, ZeroGatedSideAdapter(k=8, d=d, pooling="avg")).eval()
    if not torch.equal(a2.adapter.gate, torch.zeros_like(a2.adapter.gate)):
        raise RuntimeError("A2 gate is not zero at initialisation")
    if not torch.equal(a3.adapter.gate, torch.zeros_like(a3.adapter.gate)):
        raise RuntimeError("A3 gate is not zero at initialisation")
    a0.to(device); a2.to(device); a3.to(device)
    t0 = predict(a0, subset, cfg0, batch_size=batch_size)
    t2 = predict(a2, subset, TrainConfig(arm="A2", device=device), batch_size=batch_size)
    t3 = predict(a3, subset, TrainConfig(arm="A3", device=device), batch_size=batch_size)
    picked = [tokens[i] for i in idx.tolist()]
    return v0_report(t0, t2, t3, tokens=picked, expected_scenes=n_scenes)


def v2_report(overall_pdms: float, n_scenes: int, *,
              published: float = V2_PUBLISHED_PDMS, tolerance: float = V2_TOLERANCE,
              expected_scenes: int = V2_N_SCENES,
              components: Optional[Mapping[str, float]] = None) -> Dict:
    """A0 PDMS on full navtest must be within ``tolerance`` of ``published``. A subset is a failure."""
    out: Dict = {
        "overall_pdms": float(overall_pdms) if overall_pdms is not None else None,
        "published": float(published),
        "tolerance": float(tolerance),
        "n_scenes": int(n_scenes),
        "expected_scenes": int(expected_scenes),
        "abs_diff": None,
        "components": dict(components) if components else None,
        "pass": False,
        "reason": None,
    }
    if int(n_scenes) != int(expected_scenes):
        out["reason"] = (
            f"V2 is defined on full navtest ({expected_scenes} scenes); "
            f"refusing a subset or a different count ({n_scenes})"
        )
        return out
    if overall_pdms is None or not np.isfinite(overall_pdms):
        out["reason"] = "A0 PDMS is missing or non-finite"
        return out
    diff = abs(float(overall_pdms) - float(published))
    out["abs_diff"] = diff
    if diff <= tolerance:
        out["pass"] = True
        out["reason"] = "ok"
    else:
        out["reason"] = f"A0 PDMS {overall_pdms} is {diff} away from published {published} (tolerance {tolerance})"
    return out


def run_v2(traj_a0: np.ndarray, scorer: Callable[[np.ndarray], Mapping], *,
           expected_scenes: int = V2_N_SCENES,
           published: float = V2_PUBLISHED_PDMS, tolerance: float = V2_TOLERANCE) -> Dict:
    """Score A0 trajectories on all navtest scenes with an injected official (or test) scorer.

    ``scorer`` must return at least ``{"overall_pdms": float, "n_scenes": int}``.
    The scorer is responsible for using the official PDM metric cache and maps;
    this wrapper only enforces the pre-registered threshold and the full-split count.
    """
    traj = np.asarray(traj_a0, dtype=np.float32)
    if traj.shape[0] != expected_scenes:
        return v2_report(float("nan"), int(traj.shape[0]), published=published,
                         tolerance=tolerance, expected_scenes=expected_scenes)
    raw = dict(scorer(traj))
    return v2_report(
        raw.get("overall_pdms"),
        int(raw.get("n_scenes", traj.shape[0])),
        published=published,
        tolerance=tolerance,
        expected_scenes=expected_scenes,
        components=raw.get("components"),
    )
