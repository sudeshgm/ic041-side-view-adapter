"""Resumable Job 3 sessions: checkpoints, scoring-asset attach, per-run scores, merge.

Session C packs the metric cache and maps as kernel output so later sessions
attach them and do not re-stream. Session T trains every adapter and writes a
sha256-manifested checkpoint for each arm × seed. Sessions S1..Sk score a
fixed, pre-listed subset of arm × seed runs, reuse one loaded official scorer
and metric cache, and flush each run's per-scene PDMS before the session
limit. A final CPU merge applies the frozen decision rule to the union of
those tables. Scene set, seeds, grid and precision are unchanged.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .train import TrainConfig, assert_on_device, build_model, normalize_device, train_config_dict

# Measured Job 3 v5 V2 wall on 12,146 scenes (A0, official PDM, one T4): 1,405 s.
SCORE_SECONDS_ESTIMATE = 1405

# S1: A0 plus A1, A1b, A2, A3 (17 runs). S2: A4 and A5 (8 runs).
# S2A4: A4 seeds 0–4 only (5 runs), used when A5 is not trained.
# Sized so each session finishes inside 8.5 h at the measured serial V2 rate.
SCORE_SESSION_RUNS = {
    "S1": (
        ("A0", 0),
        ("A1", 0), ("A1", 1), ("A1", 2), ("A1", 3), ("A1", 4),
        ("A1b", 0), ("A1b", 1), ("A1b", 2),
        ("A2", 0), ("A2", 1), ("A2", 2), ("A2", 3), ("A2", 4),
        ("A3", 0), ("A3", 1), ("A3", 2),
    ),
    "S2": (
        ("A4", 0), ("A4", 1), ("A4", 2), ("A4", 3), ("A4", 4),
        ("A5", 0), ("A5", 1), ("A5", 2),
    ),
    "S2A4": (
        ("A4", 0), ("A4", 1), ("A4", 2), ("A4", 3), ("A4", 4),
    ),
}

# Arms required for the section 10 rule and for P1–P3, P5. A0 is added by decision_runs.
# A5 is the upper-bound arm (P4 only) and is not required for KILL / GO / INCONCLUSIVE.
DECISION_TRAIN_ARMS = ("A1", "A1b", "A2", "A3", "A4")

ASSET_TAR = "metric_cache.tar"
ASSET_MAPS = "nuplan-maps-v1.1.zip"


def prereg_runs(seeds: Dict[str, Sequence[int]], train_arms: Sequence[str]) -> List[Tuple[str, int]]:
    """A0 seed 0, then every trained arm × seed required by PREREG (24 + A0 = 25)."""
    out: List[Tuple[str, int]] = [("A0", 0)]
    for arm in train_arms:
        for seed in seeds[arm]:
            out.append((arm, int(seed)))
    return out


def decision_runs(seeds: Dict[str, Sequence[int]],
                  train_arms: Sequence[str] = DECISION_TRAIN_ARMS) -> List[Tuple[str, int]]:
    """A0 plus every trained arm × seed needed for the section 10 rule and P1–P3, P5 (no A5)."""
    return prereg_runs(seeds, train_arms)


def parse_score_runs(spec: str, seeds: Optional[Dict[str, Sequence[int]]] = None,
                     train_arms: Optional[Sequence[str]] = None) -> List[Tuple[str, int]]:
    """Parse 'S1', 'S2', 'S2A4', 'all', or a comma list 'A1:0,A1:1,A2:0-4'."""
    spec = (spec or "").strip()
    if not spec:
        raise ValueError("score-runs is empty")
    if spec.upper() in SCORE_SESSION_RUNS:
        return list(SCORE_SESSION_RUNS[spec.upper()])
    if spec.lower() == "all":
        if not seeds or not train_arms:
            raise ValueError("parse_score_runs('all') needs seeds and train_arms")
        return prereg_runs(seeds, train_arms)
    runs: List[Tuple[str, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"score run {part!r} must be ARM:SEED or ARM:START-END")
        arm, rest = part.split(":", 1)
        arm = arm.strip()
        rest = rest.strip()
        if "-" in rest:
            a, b = rest.split("-", 1)
            lo, hi = int(a), int(b)
            if hi < lo:
                raise ValueError(f"score run range {part!r} is empty")
            for seed in range(lo, hi + 1):
                runs.append((arm, seed))
        else:
            runs.append((arm, int(rest)))
    if not runs:
        raise ValueError("score-runs parsed to an empty list")
    return runs


def run_key(arm: str, seed: int) -> str:
    return f"{arm}_seed{int(seed)}"


def score_json_name(arm: str, seed: int) -> str:
    return f"scores_{run_key(arm, seed)}.json"


def score_npz_name(arm: str, seed: int) -> str:
    return f"scores_{run_key(arm, seed)}.npz"


def checkpoint_name(arm: str, seed: int) -> str:
    return f"{run_key(arm, seed)}.pt"


def should_stop_before_run(elapsed_sec: float, session_seconds: int, reserve_seconds: int,
                           estimate_sec: float) -> bool:
    """True when the remaining session window cannot fit one more estimated run plus reserve."""
    remaining = float(session_seconds) - float(elapsed_sec)
    return remaining < float(estimate_sec) + float(reserve_seconds)


def map_ordered(fn, items: Sequence, n_workers: int = 0) -> list:
    """Apply ``fn`` to each item, preserving order. ``n_workers`` <= 1 is serial.

    Workers are threads. The official PDM path builds a per-thread simulator when
    used that way; this helper itself does not change the per-item function, so a
    deterministic ``fn`` returns the same values as the serial loop.
    """
    items = list(items)
    if not n_workers or int(n_workers) <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=int(n_workers)) as pool:
        return list(pool.map(fn, items))


def sha256_file(path: Path, buf: int = 1 << 20) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(buf)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_replace(tmp: Path, dest: Path) -> None:
    """Replace ``dest`` with ``tmp`` in one directory-entry update (POSIX rename)."""
    dest = Path(dest)
    tmp = Path(tmp)
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, dest)


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    atomic_replace(tmp, path)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    atomic_replace(tmp, path)


def atomic_torch_save(obj, path: Path) -> None:
    """torch.save to a sibling .tmp, then rename over ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    atomic_replace(tmp, path)


def write_json(path: Path, obj) -> None:
    atomic_write_text(Path(path), json.dumps(obj, indent=1) + "\n")


def save_run_checkpoint(out_dir: Path, arm: str, seed: int, model, cfg: TrainConfig,
                        *, extra: Optional[dict] = None) -> dict:
    """Write ``ARM_seedN.pt`` (CPU state_dict + cfg) and return a manifest row with sha256."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / checkpoint_name(arm, seed)
    payload = {
        "arm": arm,
        "seed": int(seed),
        "cfg": train_config_dict(cfg),
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
    }
    if extra:
        payload.update(extra)
    atomic_torch_save(payload, path)
    rec = {
        "arm": arm,
        "seed": int(seed),
        "path": path.name,
        "sha256": sha256_file(path),
        "bytes": int(path.stat().st_size),
    }
    if extra:
        for k in ("n_trainable", "best_epoch", "adapter_params"):
            if k in extra:
                rec[k] = extra[k]
    return rec


def load_run_checkpoint(ckpt_dir: Path, arm: str, seed: int, core, device,
                        *, expected_sha256: Optional[str] = None,
                        adapter_params: Optional[int] = None):
    """Rebuild the arm on ``core`` and load the saved state_dict. Verifies sha256 when given."""
    path = Path(ckpt_dir) / checkpoint_name(arm, seed)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint missing: {path}")
    got = sha256_file(path)
    if expected_sha256 and got != expected_sha256:
        raise ValueError(f"checkpoint {path.name} SHA-256 {got} != manifest {expected_sha256}")
    blob = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg_raw = dict(blob.get("cfg") or {})
    cfg_raw["arm"] = blob.get("arm", arm)
    cfg_raw["seed"] = int(blob.get("seed", seed))
    cfg = TrainConfig(**{k: v for k, v in cfg_raw.items() if k in TrainConfig.__dataclass_fields__})
    cfg.device = normalize_device(device)
    ap = blob.get("adapter_params", adapter_params)
    model, _params = build_model(core, cfg, adapter_params=ap)
    model.load_state_dict(blob["state_dict"])
    model.to(cfg.device)
    assert_on_device(model, cfg.device)
    return model, cfg, got


def write_run_score(small: Path, arm: str, seed: int, raw: dict, expected_scenes: int) -> dict:
    """Persist one arm × seed official (or injected) score. Per-scene PDMS only, no features."""
    small = Path(small)
    small.mkdir(parents=True, exist_ok=True)
    if "per_scene" not in raw:
        raise ValueError(f"scorer must return per-scene PDMS for {arm} seed {seed}")
    ps = np.asarray(raw["per_scene"], dtype=np.float64)
    if len(ps) != expected_scenes:
        raise ValueError(f"{arm} seed {seed} per-scene PDMS length {len(ps)} != {expected_scenes}")
    rec = {
        "arm": arm,
        "seed": int(seed),
        "n_scenes": int(expected_scenes),
        "overall_pdms": float(np.mean(ps)),
        "components": raw.get("components"),
    }
    json_path = small / score_json_name(arm, seed)
    npz_path = small / score_npz_name(arm, seed)
    json_tmp = json_path.with_name(json_path.name + ".tmp")
    # numpy appends .npz unless the path already ends in .npz, so the tmp must too.
    npz_tmp = npz_path.with_name(npz_path.stem + ".tmp.npz")
    json_tmp.write_text(json.dumps(rec, indent=1) + "\n")
    np.savez(npz_tmp, per_scene=ps.astype(np.float32))
    # npz first, then json: a reader requires both, so a mid-rename pair is not treated as complete.
    atomic_replace(npz_tmp, npz_path)
    atomic_replace(json_tmp, json_path)
    return rec


def load_run_score(src: Path, arm: str, seed: int) -> Tuple[dict, np.ndarray]:
    """Load one flushed run from a small/ directory or a directory of such files."""
    src = Path(src)
    candidates = [src, src / "small", *[p for p in src.rglob("small") if p.is_dir()]]
    json_path = npz_path = None
    for root in candidates:
        j, n = root / score_json_name(arm, seed), root / score_npz_name(arm, seed)
        if j.is_file() and n.is_file():
            json_path, npz_path = j, n
            break
    if json_path is None:
        raise FileNotFoundError(f"missing scores for {arm} seed {seed} under {src}")
    rec = json.loads(json_path.read_text())
    ps = np.asarray(np.load(npz_path)["per_scene"], dtype=np.float64)
    if len(ps) != int(rec.get("n_scenes") or len(ps)):
        raise ValueError(f"{arm} seed {seed}: npz length {len(ps)} != json n_scenes {rec.get('n_scenes')}")
    rec = dict(rec)
    rec["per_scene"] = ps
    return rec, ps


def collect_scores(dirs: Sequence[Path], runs: Sequence[Tuple[str, int]]) -> Tuple[dict, dict, List[Tuple[str, int]]]:
    """Union of per-run scores. Later directories do not overwrite an already loaded run."""
    scores: dict = {}
    metrics: dict = {}
    found: List[Tuple[str, int]] = []
    missing: List[Tuple[str, int]] = []
    for arm, seed in runs:
        rec = None
        ps = None
        for d in dirs:
            try:
                rec, ps = load_run_score(d, arm, seed)
                break
            except FileNotFoundError:
                continue
        if rec is None or ps is None:
            missing.append((arm, seed))
            continue
        scores.setdefault(arm, {})[int(seed)] = ps
        metrics.setdefault(arm, {})[str(int(seed))] = {
            "overall_pdms": float(rec.get("overall_pdms", float(np.mean(ps)))),
            "n_scenes": int(rec.get("n_scenes", len(ps))),
            "components": rec.get("components"),
        }
        found.append((arm, seed))
    if missing:
        raise FileNotFoundError(
            "merge is missing scores for: " + ", ".join(f"{a}:{s}" for a, s in missing)
        )
    return scores, metrics, found


def write_manifest(path: Path, rows: Sequence[dict], extra: Optional[dict] = None) -> dict:
    doc = {"runs": list(rows)}
    if extra:
        doc.update(extra)
    write_json(path, doc)
    return doc


def load_manifest(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def format_run_key(arm: str, seed: int) -> str:
    return f"{arm}:{int(seed)}"


def remaining_train_runs(done, seeds: dict, train_arms: Sequence[str]) -> List[Tuple[str, int]]:
    """PREREG arm × seed runs not yet in ``done`` (pairs or 'ARM:N' strings), in train order."""
    have = set()
    for item in done or []:
        if isinstance(item, str) and ":" in item:
            arm, seed = item.split(":", 1)
            have.add((arm, int(seed)))
        else:
            have.add((item[0], int(item[1])))
    return [(arm, int(seed)) for arm in train_arms for seed in seeds[arm] if (arm, int(seed)) not in have]


def format_run_list(runs: Sequence[Tuple[str, int]]) -> str:
    return ", ".join(format_run_key(arm, seed) for arm, seed in runs) if runs else "(none)"


def train_session_stop_message(arm: str, seed: int, remaining: Sequence[Tuple[str, int]],
                               *, when: str = "before") -> str:
    """stopped:session message for a train session, including the unfinished arm × seeds."""
    where = "before training" if when == "before" else "during"
    return (
        f"session budget exhausted {where} {arm} seed {seed}; "
        f"remaining {format_run_list(remaining)}"
    )


def manifest_entry(manifest, arm: str, seed: int) -> Optional[dict]:
    if not manifest:
        return None
    rows = manifest.get("runs", manifest) if isinstance(manifest, dict) else manifest
    seed = int(seed)
    for row in rows or []:
        if row.get("arm") == arm and int(row.get("seed")) == seed:
            return row
    return None


def merge_manifest_rows(old_rows: Sequence[dict], new_rows: Sequence[dict],
                        seeds: dict, train_arms: Sequence[str]) -> List[dict]:
    """Keep earlier entries, overwrite or append with ``new_rows``, emit in train order."""
    by_key = {}
    for row in list(old_rows or []) + list(new_rows or []):
        if not row:
            continue
        by_key[(row["arm"], int(row["seed"]))] = dict(row)
    out = []
    for arm in train_arms:
        for seed in seeds[arm]:
            rec = by_key.get((arm, int(seed)))
            if rec is not None:
                out.append(rec)
    # Any unexpected extra rows (should not happen) stay at the end.
    known = {(arm, int(seed)) for arm in train_arms for seed in seeds[arm]}
    for key, rec in by_key.items():
        if key not in known:
            out.append(rec)
    return out


def matching_resume_record(path: Path, arm: str, seed: int, manifest) -> Tuple[Optional[dict], str]:
    """Return (manifest_row, 'match') when the file exists and sha256 matches the manifest.

    Otherwise return (None, reason) with one of: missing, no_manifest_entry, sha256_mismatch.
    """
    path = Path(path)
    if not path.is_file():
        return None, "missing"
    got = sha256_file(path)
    row = manifest_entry(manifest, arm, seed)
    if row is None:
        return None, "no_manifest_entry"
    want = str(row.get("sha256") or "")
    if not want or got != want:
        return None, "sha256_mismatch"
    rec = dict(row)
    rec["arm"] = arm
    rec["seed"] = int(seed)
    rec["path"] = path.name
    rec["sha256"] = got
    rec["bytes"] = int(path.stat().st_size)
    return rec, "match"


def collect_manifest_rows(dirs: Sequence[Path]) -> List[dict]:
    """First-seen manifest row for each arm × seed, searching each dir and its small/."""
    rows: List[dict] = []
    seen = set()
    for d in dirs:
        if d is None:
            continue
        d = Path(d)
        for cand in (d / "checkpoints_manifest.json", d / "small" / "checkpoints_manifest.json", d):
            path = cand if cand.suffix == ".json" else cand
            if cand.is_dir():
                path = cand / "checkpoints_manifest.json"
            if not path.is_file():
                continue
            try:
                doc = load_manifest(path)
            except (OSError, json.JSONDecodeError):
                continue
            for row in doc.get("runs") or []:
                key = (row.get("arm"), int(row.get("seed", -1)))
                if key in seen or key[0] is None:
                    continue
                seen.add(key)
                rows.append(dict(row))
    return rows


def recorded_lr_path(dirs: Sequence[Path], arm: str) -> Optional[Path]:
    for d in dirs:
        if d is None:
            continue
        d = Path(d)
        for cand in (d / f"lr_{arm}.json", d / "small" / f"lr_{arm}.json"):
            if cand.is_file():
                return cand
    return None


def load_recorded_lr(dirs: Sequence[Path], arm: str) -> Optional[dict]:
    path = recorded_lr_path(dirs, arm)
    if path is None:
        return None
    try:
        doc = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(doc, dict) or "best_lr" not in doc:
        return None
    doc = dict(doc)
    doc["_path"] = str(path)
    return doc
def load_recorded_lr(dirs: Sequence[Path], arm: str) -> Optional[dict]:
    path = recorded_lr_path(dirs, arm)
    if path is None:
        return None
    try:
        doc = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(doc, dict) or "best_lr" not in doc:
        return None
    doc = dict(doc)
    doc["_path"] = str(path)
    return doc



def parse_checkpoint_name(name: str):
    """Parse ``A1_seed0.pt`` or ``A1:0`` into (arm, seed) or None."""
    name = Path(str(name)).name
    if name.endswith(".pt"):
        name = name[:-3]
    if name.endswith(".train_state"):
        name = name[: -len(".train_state")]
    if ":" in name and "_seed" not in name:
        arm, seed = name.split(":", 1)
        try:
            return arm, int(seed)
        except ValueError:
            return None
    if "_seed" in name:
        arm, _, seed = name.partition("_seed")
        try:
            return arm, int(seed)
        except ValueError:
            return None
    return None


def load_expected_ckpt_shas(path: Path) -> dict:
    """Map (arm, seed) -> sha256 from a sha256sum-style file or a JSON object."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"expected checkpoint sha file missing: {path}")
    text = path.read_text()
    out = {}
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        doc = json.loads(text)
        rows = doc
        if isinstance(doc, dict):
            if "runs" in doc:
                rows = doc["runs"]
            else:
                rows = [{"path": k, "sha256": v} for k, v in doc.items()]
        for row in rows:
            if not isinstance(row, dict):
                continue
            parsed = parse_checkpoint_name(row.get("path") or row.get("name") or "")
            if parsed is None and row.get("arm") is not None:
                parsed = (row["arm"], int(row["seed"]))
            sha = row.get("sha256") or row.get("hash")
            if parsed and sha:
                out[parsed] = str(sha).lower()
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        sha, name = parts[0], parts[1]
        if name.startswith("*"):
            name = name[1:]
        parsed = parse_checkpoint_name(name)
        if parsed and len(sha) == 64:
            out[parsed] = sha.lower()
    return out


def checkpoint_is_complete(path: Path) -> tuple:
    """Return (True, sha256) if ``path`` loads as a complete Job 3 checkpoint, else (False, reason)."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size < 64:
        return False, "missing_or_truncated"
    try:
        blob = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception as e:
        return False, f"load_failed:{type(e).__name__}"
    if not isinstance(blob, dict) or "state_dict" not in blob:
        return False, "incomplete_no_state_dict"
    sd = blob.get("state_dict") or {}
    if not isinstance(sd, dict) or not sd:
        return False, "incomplete_empty_state_dict"
    if any(v is None for v in sd.values()):
        return False, "incomplete_null_tensor"
    return True, sha256_file(path)


def accept_existing_checkpoint(path: Path, arm: str, seed: int, *,
                               manifest=None, expected_shas=None) -> tuple:
    """Decide whether an on-disk ``.pt`` can be reused.

    Preference: ``expected_shas`` (a known-good pin) over a possibly stale
    manifest, then a complete load if neither pin covers this run.
    Returns (record, reason) with reason one of: match_expected, match_manifest,
    loaded_complete, missing, sha256_mismatch, incomplete.
    """
    path = Path(path)
    seed = int(seed)
    expected = None
    if expected_shas:
        expected = expected_shas.get((arm, seed))
    if not path.is_file():
        return None, "missing"
    got = sha256_file(path)
    if expected:
        if got != expected:
            return None, "sha256_mismatch"
        ok, detail = checkpoint_is_complete(path)
        if not ok:
            return None, "incomplete"
        rec = {"arm": arm, "seed": seed, "path": path.name, "sha256": got,
               "bytes": int(path.stat().st_size)}
        row = manifest_entry(manifest, arm, seed) if manifest is not None else None
        if row:
            for k in ("n_trainable", "best_epoch", "adapter_params"):
                if k in row:
                    rec[k] = row[k]
        return rec, "match_expected"
    rec, reason = matching_resume_record(path, arm, seed, manifest)
    if rec is not None:
        return rec, "match_manifest"
    if reason == "sha256_mismatch":
        return None, "sha256_mismatch"
    # Stale or missing manifest entry: accept a complete, loadable file and record its sha.
    ok, detail = checkpoint_is_complete(path)
    if not ok:
        return None, "incomplete" if reason != "missing" else reason
    rec = {"arm": arm, "seed": seed, "path": path.name, "sha256": detail,
           "bytes": int(path.stat().st_size)}
    return rec, "loaded_complete"


def train_state_name(arm: str, seed: int) -> str:
    return f"{run_key(arm, seed)}.train_state.pt"


def save_train_state(out_dir: Path, arm: str, seed: int, state: dict) -> Path:
    path = Path(out_dir) / train_state_name(arm, seed)
    payload = dict(state)
    payload["arm"] = arm
    payload["seed"] = int(seed)
    payload["complete"] = False
    atomic_torch_save(payload, path)
    return path


def load_train_state(out_dir: Path, arm: str, seed: int) -> Optional[dict]:
    path = Path(out_dir) / train_state_name(arm, seed)
    if not path.is_file() or path.stat().st_size < 64:
        return None
    try:
        blob = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception:
        return None
    if not isinstance(blob, dict) or blob.get("arm") not in (None, arm):
        return None
    if "model_state" not in blob and "state_dict" not in blob:
        return None
    return blob


def clear_train_state(out_dir: Path, arm: str, seed: int) -> None:
    path = Path(out_dir) / train_state_name(arm, seed)
    if path.is_file():
        path.unlink()
    tmp = path.with_name(path.name + ".tmp")
    if tmp.is_file():
        tmp.unlink()


def existing_run_score_ok(src: Path, arm: str, seed: int, expected_scenes: int):
    """Return (rec, per_scene) if a flushed score pair is complete and the right length."""
    try:
        rec, ps = load_run_score(src, arm, seed)
    except (FileNotFoundError, ValueError, OSError, KeyError):
        return None, None
    if len(ps) != int(expected_scenes):
        return None, None
    return rec, ps


def find_asset_bundle(root: Path) -> dict:
    """Locate compressed and/or extracted scoring assets under ``root`` (kernel output)."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"assets dir missing: {root}")
    search = [root]
    for name in ("scoring_assets", "job3", "assets"):
        p = root / name
        if p.is_dir():
            search.append(p)
    # Also one level of subdirectories (Kaggle sometimes nests the work dir).
    try:
        search.extend(p for p in root.iterdir() if p.is_dir())
    except OSError:
        pass
    tar = maps = cache_root = maps_root = None
    seen = set()
    for base in search:
        if base in seen:
            continue
        seen.add(base)
        t, m = base / ASSET_TAR, base / ASSET_MAPS
        if t.is_file() and tar is None:
            tar = t
        if m.is_file() and maps is None:
            maps = m
        # extracted cache: a directory named metric_cache or containing token folders + metadata
        for cand in (base / "metric_cache", base / "metric_cache_extract" / "metric_cache", base):
            if cache_root is None and cand.is_dir() and (
                (cand / "metadata.csv").is_file() or list(cand.glob("**/metric_cache.pkl"))
            ):
                # Prefer a real cache root, not the bundle root just because it exists.
                if cand != base or (cand / "metadata.csv").is_file():
                    cache_root = cand
        for cand in (base / "maps", base / "maps_extract" / "maps", base / "nuplan-maps-v1.0"):
            if maps_root is None and cand.is_dir():
                maps_root = cand
    if tar is None and maps is None and cache_root is None and maps_root is None:
        raise FileNotFoundError(f"no metric cache or maps under {root}")
    return {
        "metric_cache_tar": tar,
        "maps_zip": maps,
        "cache_root": cache_root,
        "maps_root": maps_root,
        "root": root,
    }


def find_checkpoint_dir(root: Path) -> Path:
    root = Path(root)
    for cand in (root, root / "checkpoints", root / "job3" / "checkpoints"):
        if cand.is_dir() and (any(cand.glob("A*_seed*.pt")) or (cand / "checkpoints_manifest.json").is_file()):
            return cand
    # Nested work dir
    for manifest in root.rglob("checkpoints_manifest.json"):
        return manifest.parent
    pts = list(root.rglob("A*_seed*.pt"))
    if pts:
        return pts[0].parent
    raise FileNotFoundError(f"no Job 3 checkpoints under {root}")


def _as_int(value, default=0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _manifest_asset_bytes(doc: dict) -> int:
    """Sum metric_cache.tar and maps zip sizes recorded in a packed-asset manifest."""
    if not isinstance(doc, dict):
        return 0
    total = 0
    found = False
    for key in (ASSET_TAR, ASSET_MAPS):
        entry = doc.get(key)
        if isinstance(entry, dict) and "bytes" in entry:
            total += _as_int(entry.get("bytes"))
            found = True
    return total if found else 0


def _status_streamed_bytes(path: Path) -> Optional[int]:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(doc, dict) or "streamed_bytes" not in doc:
        return None
    return _as_int(doc.get("streamed_bytes"))


def prior_billed_bytes(root=None, bundle=None) -> int:
    """Bytes already billed by the cache session that packed these assets.

    Prefer a positive ``status.json`` ``streamed_bytes`` (includes retries).
    If every status file is missing or reports 0 (the v6 cache session flushed
    0 because of a bookkeeping bug), fall back to the sum of asset sizes in
    ``ASSETS_MANIFEST.json`` / ``assets_manifest.json``.
    """
    seeds = []
    if bundle:
        if bundle.get("root") is not None:
            seeds.append(Path(bundle["root"]))
        for key in ("metric_cache_tar", "maps_zip"):
            p = bundle.get(key)
            if p is not None:
                seeds.append(Path(p).parent)
    if root is not None:
        seeds.append(Path(root))

    expanded = []
    seen = set()
    for d in seeds:
        for cand in (
            d,
            d / "small",
            d / "scoring_assets",
            d / "job3",
            d / "job3" / "small",
            d / "job3" / "scoring_assets",
            d.parent,
            d.parent / "small",
            d.parent / "job3" / "small",
            d.parent / "scoring_assets",
        ):
            try:
                key = cand.resolve() if cand.exists() else cand
            except OSError:
                key = cand
            if key in seen:
                continue
            seen.add(key)
            expanded.append(cand)

    status_values = []
    manifest_values = []
    for d in expanded:
        v = _status_streamed_bytes(d / "status.json")
        if v is not None:
            status_values.append(v)
        for name in ("ASSETS_MANIFEST.json", "assets_manifest.json"):
            p = d / name
            if not p.is_file():
                continue
            try:
                doc = json.loads(p.read_text())
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            n = _manifest_asset_bytes(doc)
            if n:
                manifest_values.append(n)
    for v in status_values:
        if v > 0:
            return v
    if manifest_values:
        return max(manifest_values)
    return 0
