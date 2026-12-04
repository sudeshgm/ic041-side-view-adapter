#!/usr/bin/env python3
"""Job 3 orchestrator: V0, then preflight, then V2, then train and score A1–A5 on cached features.

Free single T4. Scoring assets (metric_cache + maps) are streamed under
JOB3_STREAM_LIMIT_BYTES = 6,410,358,417. Navtest features come from the v5
extraction kernel output (attached, not re-streamed). Training/validation
features come from the job 1 extraction kernel output (attached). The
released checkpoint is attached and hashed, not downloaded. A6 is not run.

If V0 or V2 fails, the job stops and reports before any trained arm.
If a session is lost partway, the job stops and reports; it does not
silently restart or re-stream assets already billed. Checkpoints and per-run
scores are written under --work as they finish so a later scoring session can
resume without retraining. Scoring sessions attach the packed metric cache and
maps as a kernel source and do not stream them again. See gpu_jobs/job3_train_arms.md.
"""
from __future__ import annotations

import argparse, hashlib, json, os, shutil, sys, time, traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from ic041.analysis import annotate_a3_status, annotate_a5_status, decide, nearest_train_distance, paired_bootstrap_G, predicted_effects, stratified_report
from ic041.subsets import label_scenes
from ic041.data import SHARD_KEYS, load_shards
from ic041.netstream import CurlError, StreamLimitExceeded, download_verified
from ic041.planner import D_MODEL, N_TOK, PlannerCore, load_released_state_dict
from ic041.train import TrainConfig, build_model, is_cuda_device, normalize_device, predict, select_lr, train
from ic041.validity import (
    V2_N_SCENES, V2_PUBLISHED_PDMS, V2_TOLERANCE,
    run_v0, run_v2, v2_report,
)
from ic041.pdm_score import (
    PREFLIGHT_N, PDMScoreError, env_gate_requirement_error, load_maps_pin_from_repo,
    make_official_scorer, preflight_official_scorer, resolve_maps_root,
    rewrite_metric_cache_metadata, run_env_gate,
)
from ic041.job3_sessions import (
    ASSET_MAPS, ASSET_TAR, SCORE_SECONDS_ESTIMATE, SCORE_SESSION_RUNS,
    accept_existing_checkpoint, atomic_write_text, checkpoint_name, clear_train_state,
    collect_manifest_rows, collect_scores, decision_runs, existing_run_score_ok,
    find_asset_bundle, find_checkpoint_dir, format_run_key, load_expected_ckpt_shas,
    load_recorded_lr, load_run_checkpoint, load_run_score, load_train_state,
    merge_manifest_rows, parse_score_runs, prereg_runs, prior_billed_bytes,
    remaining_train_runs, save_run_checkpoint, save_train_state,
    should_stop_before_run, train_session_stop_message, write_manifest,
    write_run_score,
)

# Byte constants (exact integers, not int(round(gb * 1e9))).
METRIC_CACHE_BYTES = 3_182_510_080
METRIC_CACHE_SHA256 = "9107c2ce88e62e75c2e5cbdcf5d8417a6ebb4acdc4ff1c4caa850a27239d88d5"
METRIC_CACHE_URL = "https://huggingface.co/datasets/LinhanWang/Drive-JEPA/resolve/main/metric_cache.tar"
MAPS_BYTES = 970_997_691
MAPS_URL = "https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip"
SCORING_ASSETS_BYTES = METRIC_CACHE_BYTES + MAPS_BYTES  # 4,153,507,771
JOB2_V5_STREAM_BYTES = 129_081_644_427
STUDY_CAP_BYTES_AFTER_V5 = 304_000_000_000  # identity after Job 2 v5, before Job 3 v1
JOB3_V1_STREAM_BYTES = 4_153_507_771  # measured v1 bill (no retries): metric_cache + maps
JOB3_V2_STREAM_BYTES = 4_153_507_771  # measured v2 bill (no retries): metric_cache + maps
JOB3_V3_STREAM_BYTES = 4_153_507_771  # measured v3 bill (no retries): metric_cache + maps
JOB3_V5_STREAM_BYTES = 4_153_507_771  # measured v5 bill (no retries): metric_cache + maps; v4 billed 0 B
JOB3_V6_CACHE_STREAM_BYTES = 4_153_507_771  # measured session-C bill (no retries): metric_cache + maps
STUDY_CAP_BYTES = (
    STUDY_CAP_BYTES_AFTER_V5
    + JOB3_V1_STREAM_BYTES + JOB3_V2_STREAM_BYTES + JOB3_V3_STREAM_BYTES
    + JOB3_V5_STREAM_BYTES + JOB3_V6_CACHE_STREAM_BYTES
)  # 324,767,538,855
STUDY_REMAINING_BYTES = 2_256_850_646
JOB3_PLANNED_STREAM_BYTES = SCORING_ASSETS_BYTES
JOB3_STREAM_LIMIT_BYTES = 6_410_358_417  # planned scoring + remaining under 304 GB
JOB3_STREAM_LIMIT_GB = JOB3_STREAM_LIMIT_BYTES / 1e9  # 6.410358417; display only
CKPT_SHA256 = "982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237"
# The notebook requires --assert-head equal to the final pushed cpu-agent tip
# (git rev-parse HEAD on the checkout used for the run). This constant is left
# empty so it cannot silently pin an ancestor; the flag is the pin.
JOB3_HEAD = ""

TRAIN_ARMS = ("A1", "A1b", "A2", "A3", "A4", "A5")  # A6 excluded; A0 is not trained
SEEDS = {
    "A1": (0, 1, 2, 3, 4),
    "A1b": (0, 1, 2),
    "A2": (0, 1, 2, 3, 4),
    "A3": (0, 1, 2),
    "A4": (0, 1, 2, 3, 4),
    "A5": (0, 1, 2),
}
LRS = (3e-4, 1e-3, 3e-3)
DEFAULT_EPOCHS = 20
DEFAULT_BATCH = 128
# Frozen PREREG.md §7 reading-rule sentence, quoted verbatim (including the minus sign and ×).
PREREG_S7_READING_RULE = (
    "if the A2 − A1best gain is ≥ 2× SD overall in the subset but < 1× SD in the far stratum, "
    "the verdict text must say the gain is not shown to survive away from training roads."
)
PREREG_S7_VERDICT_CLAUSE = "the gain is not shown to survive away from training roads."
# Kaggle may mount a notebook output as /kaggle/input/notebooks/<owner>/<slug>/ or /kaggle/input/<slug>/.
KAGGLE_INPUT_PREFIXES = ("/kaggle/input/notebooks", "/kaggle/input")
NAVTEST_FEATURE_GLOBS = ("pass*_[0-9][0-9].npz",)
TRAIN_FEATURE_GLOBS = ("train_*.npz", "val_*.npz")


def resolve_stream_limit_bytes(stream_limit_gb=None, stream_limit_bytes=None) -> int:
    """Enforced cap is JOB3_STREAM_LIMIT_BYTES exactly, not a rounded GB value."""
    if stream_limit_bytes is not None:
        return int(stream_limit_bytes)
    if stream_limit_gb is None or stream_limit_gb == JOB3_STREAM_LIMIT_GB or stream_limit_gb == float("6.410358417"):
        return JOB3_STREAM_LIMIT_BYTES
    return int(round(stream_limit_gb * 1e9))


def stream_allows(already: int, next_bytes: int, cap: int) -> bool:
    """True iff reading ``next_bytes`` more would stay at or under the cap."""
    return already + next_bytes <= cap


def make_job3_stream_hook(cap: int = JOB3_STREAM_LIMIT_BYTES):
    """Production hook: verified HTTP/1.1 curl, at most 3 attempts, retried bytes billed.

    ``hook(url, dest, size, sha, already_streamed=0, reserved_after=0)`` returns billed bytes
    (including failed attempts). Stops with StreamLimitExceeded if a further try plus later
    reserved assets would exceed ``cap``. Maps SHA is recorded by the caller when unpinned.
    """

    def hook(url, dest, size, sha, already_streamed=0, reserved_after=0):
        info = download_verified(
            url, dest, expected_size=size, expected_sha256=sha,
            already_streamed=already_streamed, cap=cap, reserved_after=reserved_after,
            max_attempts=3,
        )
        return int(info["bytes"])

    hook.__name__ = "job3_verified_curl_hook"
    hook.job3_verified = True
    hook.cap = cap
    hook.max_attempts = 3
    return hook


def _call_stream_hook(hook, url, dest, size, sha, already_streamed, reserved_after=0):
    if getattr(hook, "job3_verified", False):
        return hook(url, dest, size, sha, already_streamed=already_streamed, reserved_after=reserved_after)
    return hook(url, dest, size, sha)


def feature_dir_candidates(user_path=None, slug=None, input_prefixes=None):
    """Mount roots to search under both Kaggle input forms of ``slug`` and the given path.

    Jobs 1 and 2 used ``--work /kaggle/working/job1`` and ``--work /kaggle/working/job2``
    (``private_dir`` unset, so shards are at ``work/private``). The notebook output therefore
    remounts as ``<mount>/job1/private`` and ``<mount>/job2/private``. Also try the mount
    root, ``root/private``, and the generic ``root/*/private``.
    """
    prefixes = tuple(input_prefixes) if input_prefixes is not None else KAGGLE_INPUT_PREFIXES
    out = []

    def add(p):
        p = Path(p)
        extras = [p, p / "private", p / "job1" / "private", p / "job2" / "private"]
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_dir():
                    extras.append(child / "private")
        for c in extras:
            if c not in out:
                out.append(c)

    if user_path:
        add(user_path)
    if slug:
        slug = str(slug).strip().strip("/")
        name = slug.split("/", 1)[1] if "/" in slug else slug
        for prefix in prefixes:
            add(Path(prefix) / slug)
            if name != slug:
                add(Path(prefix) / name)
    return out


def resolve_feature_dir(user_path, slug, kind: str, input_prefixes=None) -> Path:
    """Return the unique directory that holds the expected shards.

    Navtest shards are Job 2 ``job2/private/pass01_*.npz``. Train/val shards are Job 1
    ``job1/private/train_*.npz`` and ``job1/private/val_*.npz``. SHA256SUMS.txt is written
    by both jobs to the sibling ``small/`` directory (``work/small/SHA256SUMS.txt``).
    Raises FileNotFoundError if none match, ValueError if more than one distinct directory
    matches (ambiguous).
    """
    if kind == "navtest":
        patterns = NAVTEST_FEATURE_GLOBS
    elif kind == "train":
        patterns = TRAIN_FEATURE_GLOBS
    else:
        raise ValueError(kind)
    tried = feature_dir_candidates(user_path, slug, input_prefixes=input_prefixes)
    matches = []
    seen = set()
    for c in tried:
        if c.is_dir() and all(sorted(c.glob(pat)) for pat in patterns):
            try:
                key = c.resolve()
            except OSError:
                key = c
            if key not in seen:
                seen.add(key)
                matches.append(c)
    kind_hint = ("pass01_*.npz (navtest, Job 2 job2/private/)" if kind == "navtest"
                 else "train_*.npz and val_*.npz (job 1 job1/private/)")
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        listed = ", ".join(str(p) for p in matches)
        raise ValueError(
            f"{kind} feature shards are ambiguous: more than one matching directory ({kind_hint}): {listed}"
        )
    listed = ", ".join(str(p) for p in tried) or "(no candidates)"
    raise FileNotFoundError(
        f"{kind} feature shards ({kind_hint}) were not found. Tried: {listed}. "
        "Attach the extraction kernel output; Kaggle may mount it as "
        "/kaggle/input/notebooks/<owner>/<slug>/ or /kaggle/input/<slug>/, "
        "with shards under job1/private or job2/private (or private/)."
    )


def verify_shard_manifest(shard_dir: Path, patterns) -> Optional[Dict]:
    """If a SHA256SUMS.txt sits next to the shards or in a sibling small/, check the files we will load."""
    candidates = [
        shard_dir / "SHA256SUMS.txt",
        shard_dir / "SHA256SUMS",
        shard_dir.parent / "small" / "SHA256SUMS.txt",
        shard_dir.parent / "SHA256SUMS.txt",
    ]
    sums = next((p for p in candidates if p.is_file()), None)
    if sums is None:
        return None
    want = {}
    for line in sums.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 64:
            want[parts[-1].lstrip("*")] = parts[0]
    files = []
    for pat in patterns:
        files.extend(sorted(shard_dir.glob(pat)))
    checked, mismatches = [], []
    for f in files:
        expected = want.get(f.name)
        if expected is None:
            continue
        got = sha256_file(f)
        checked.append(f.name)
        if got != expected:
            mismatches.append({"file": f.name, "expected": expected, "got": got})
    if mismatches:
        raise ValueError(f"shard manifest {sums} hash mismatch: {mismatches}")
    return {"manifest": str(sums), "checked": checked, "n_shards": len(files)}


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return obj


def attach_analysis(scores, labels, navtest, train_data, decision: Dict) -> Dict:
    """Bootstrap CI of G, near/far strata from shard ego poses, predicted effects, §7 reading rule."""
    labels = np.asarray(labels)
    test_xy = np.asarray(navtest["ego_pose"])[:, :2]
    train_xy = np.asarray(train_data["ego_pose"])[:, :2]
    dist = nearest_train_distance(
        test_xy, np.asarray(navtest["map_location"]),
        train_xy, np.asarray(train_data["map_location"]),
    )
    boot = paired_bootstrap_G(scores, labels, n_boot=10_000, seed=0)
    strata = stratified_report(scores, labels, dist)
    pred = predicted_effects(scores, labels, dist)
    decision = dict(decision)
    decision["bootstrap_G"] = {
        "G_point": boot["G_point"],
        "ci95": [boot["ci95"][0], boot["ci95"][1]],
        "n_scenes": boot["n_scenes"],
        "n_boot": 10_000,
    }
    decision["stratified"] = jsonable(strata)
    decision["predicted_effects"] = jsonable(pred)
    decision["reading_rule"] = PREREG_S7_READING_RULE
    decision["reading_rule_applies"] = bool(strata.get("gain_not_shown_to_survive_far"))
    if decision["reading_rule_applies"]:
        # Quote the frozen §7 sentence verbatim when the rule applies.
        decision["verdict_text"] = (
            f"{decision['verdict']}: {PREREG_S7_VERDICT_CLAUSE} "
            f"({PREREG_S7_READING_RULE})"
        )
    else:
        decision["verdict_text"] = decision["verdict"]
    tokens = [str(x) for x in np.asarray(navtest["token"]).tolist()]
    maps = [str(x) for x in np.asarray(navtest["map_location"]).tolist()]
    strata_lab = np.where(np.isinf(dist), "held_out_map", np.where(dist < 10.0, "near", "far"))
    label_rows = [
        {
            "token": tokens[i],
            "label": str(labels[i]),
            "map_location": maps[i],
            "dist_m": None if np.isinf(dist[i]) else float(dist[i]),
            "stratum": str(strata_lab[i]),
        }
        for i in range(len(labels))
    ]
    counts = {
        "TURN": int((labels == "TURN").sum()),
        "LCM": int((labels == "LCM").sum()),
        "OTHER": int((labels == "OTHER").sum()),
        "primary_subset": int((labels != "OTHER").sum()),
        "near": int((strata_lab == "near").sum()),
        "far": int((strata_lab == "far").sum()),
        "held_out_map": int((strata_lab == "held_out_map").sum()),
        "n_scenes": int(len(labels)),
        "note": (
            "Per-scene labels are kinematic/location metadata (token, TURN/LCM/OTHER, near/far, "
            "distance, map), not features. DATA.md and PREREG forbid committing raw images and "
            "per-scene features; token-level manifests of this kind are already small outputs "
            "(e.g. manifest_navtest_tokens.csv)."
        ),
    }
    return {"decision": decision, "label_rows": label_rows, "label_counts": counts, "dist": dist}


def attach_analysis_from_label_rows(scores, label_rows, decision: Dict) -> Dict:
    """Rebuild bootstrap, strata and the reading rule from flushed label rows (CPU merge)."""
    labels = np.asarray([r["label"] for r in label_rows])
    dist = np.array([
        (np.inf if r.get("dist_m") is None or r.get("dist_m") == "" else float(r["dist_m"]))
        for r in label_rows
    ], dtype=np.float64)
    boot = paired_bootstrap_G(scores, labels, n_boot=10_000, seed=0)
    strata = stratified_report(scores, labels, dist)
    pred = predicted_effects(scores, labels, dist)
    decision = dict(decision)
    decision["bootstrap_G"] = {
        "G_point": boot["G_point"],
        "ci95": [boot["ci95"][0], boot["ci95"][1]],
        "n_scenes": boot["n_scenes"],
        "n_boot": 10_000,
    }
    decision["stratified"] = jsonable(strata)
    decision["predicted_effects"] = jsonable(pred)
    decision["reading_rule"] = PREREG_S7_READING_RULE
    decision["reading_rule_applies"] = bool(strata.get("gain_not_shown_to_survive_far"))
    if decision["reading_rule_applies"]:
        decision["verdict_text"] = (
            f"{decision['verdict']}: {PREREG_S7_VERDICT_CLAUSE} "
            f"({PREREG_S7_READING_RULE})"
        )
    else:
        decision["verdict_text"] = decision["verdict"]
    counts = {
        "TURN": int((labels == "TURN").sum()),
        "LCM": int((labels == "LCM").sum()),
        "OTHER": int((labels == "OTHER").sum()),
        "primary_subset": int((labels != "OTHER").sum()),
        "near": int(sum(1 for r in label_rows if r.get("stratum") == "near")),
        "far": int(sum(1 for r in label_rows if r.get("stratum") == "far")),
        "held_out_map": int(sum(1 for r in label_rows if r.get("stratum") == "held_out_map")),
        "n_scenes": int(len(labels)),
    }
    return {"decision": decision, "label_rows": list(label_rows), "label_counts": counts, "dist": dist}


def load_label_rows(src: Path):
    import csv
    src = Path(src)
    paths = [src / "navtest_stratum_labels.csv", src / "small" / "navtest_stratum_labels.csv"]
    paths.extend(src.rglob("navtest_stratum_labels.csv"))
    for path in paths:
        if path.is_file():
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                if r.get("dist_m") in ("", None):
                    r["dist_m"] = None
                elif r.get("dist_m") is not None:
                    r["dist_m"] = float(r["dist_m"])
            return rows, path
    raise FileNotFoundError(f"navtest_stratum_labels.csv not found under {src}")


def label_analysis_from_features(navtest, train_data, labels) -> Dict:
    """Build label rows and counts from shard ego poses (no arm scores required)."""
    labels = np.asarray(labels)
    test_xy = np.asarray(navtest["ego_pose"])[:, :2]
    train_xy = np.asarray(train_data["ego_pose"])[:, :2]
    dist = nearest_train_distance(
        test_xy, np.asarray(navtest["map_location"]),
        train_xy, np.asarray(train_data["map_location"]),
    )
    tokens = [str(x) for x in np.asarray(navtest["token"]).tolist()]
    maps = [str(x) for x in np.asarray(navtest["map_location"]).tolist()]
    strata_lab = np.where(np.isinf(dist), "held_out_map", np.where(dist < 10.0, "near", "far"))
    label_rows = [
        {
            "token": tokens[i],
            "label": str(labels[i]),
            "map_location": maps[i],
            "dist_m": None if np.isinf(dist[i]) else float(dist[i]),
            "stratum": str(strata_lab[i]),
        }
        for i in range(len(labels))
    ]
    counts = {
        "TURN": int((labels == "TURN").sum()),
        "LCM": int((labels == "LCM").sum()),
        "OTHER": int((labels == "OTHER").sum()),
        "primary_subset": int((labels != "OTHER").sum()),
        "near": int((strata_lab == "near").sum()),
        "far": int((strata_lab == "far").sum()),
        "held_out_map": int((strata_lab == "held_out_map").sum()),
        "n_scenes": int(len(labels)),
    }
    return {"label_rows": label_rows, "label_counts": counts, "dist": dist}


def write_label_outputs(small: Path, analysis: Dict) -> None:
    import csv
    path = small / "navtest_stratum_labels.csv"
    rows = analysis["label_rows"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["token", "label", "map_location", "dist_m", "stratum"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    write_json(small / "navtest_label_counts.json", analysis["label_counts"])


def gate_before_training(v0_pass: Optional[bool], v2_pass: Optional[bool]) -> Dict:
    """PREREG section 8: a failed validity check is INVALID, not KILL, and no trained arm is run.

    Incomplete (None) also blocks training: the job stops and reports rather than
    scoring or training on a partial check.
    """
    if v0_pass is True and v2_pass is True:
        return {"proceed": True, "verdict": None, "reason": "V0 and V2 passed"}
    if v0_pass is False or v2_pass is False:
        failed = []
        if v0_pass is False:
            failed.append("V0")
        if v2_pass is False:
            failed.append("V2")
        return {"proceed": False, "verdict": "INVALID", "reason": "failed: " + ",".join(failed),
                "stop": "stopped:" + failed[0]}
    missing = [n for n, p in (("V0", v0_pass), ("V2", v2_pass)) if p is not True]
    return {"proceed": False, "verdict": "INCONCLUSIVE", "reason": "incomplete: " + ",".join(missing),
            "stop": "stopped:" + missing[0]}


def sha256_file(path: Path, buf: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    atomic_write_text(Path(path), json.dumps(jsonable(obj), indent=1) + "\n")


def pack_small(small: Path, names: List[str], dest: Path) -> None:
    """Write small outputs plus SHA256SUMS.txt of the other members into dest."""
    import tarfile
    dest.parent.mkdir(parents=True, exist_ok=True)
    members: List[str] = []
    seen = set()
    for n in names:
        if n in seen or n == "SHA256SUMS.txt":
            continue
        p = small / n
        if p.is_file():
            members.append(n)
            seen.add(n)
    sums_path = small / "SHA256SUMS.txt"
    lines = [f"{sha256_file(small / n)}  {n}" for n in members]
    sums_path.write_text("\n".join(lines) + ("\n" if lines else ""))
    with tarfile.open(dest, "w:gz") as tar:
        for n in members:
            tar.add(small / n, arcname=n)
        tar.add(sums_path, arcname="SHA256SUMS.txt")


def _load_core_from_ckpt(ckpt_path: Path) -> PlannerCore:
    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    core = PlannerCore()
    load_released_state_dict(core, sd)
    core.eval()
    return core


def default_scorer_unavailable(*_a, **_k):
    raise RuntimeError(
        "official PDM scoring requires the metric cache, the nuPlan maps, and the "
        "pinned Drive-JEPA / NAVSIM code on the Job 3 host; it is not run here"
    )



def find_metric_cache_root(extract_dir: Path) -> Path:
    extract_dir = Path(extract_dir)
    for cand in (extract_dir / "metric_cache", extract_dir):
        if (cand / "metadata").is_dir():
            return cand
    raise FileNotFoundError(f"extracted metric cache metadata/ not found under {extract_dir}")


def extract_metric_cache_tar(tarball: Path, dest: Path) -> Path:
    import tarfile
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tarball) as tf:
        tf.extractall(dest)
    return find_metric_cache_root(dest)


def extract_maps_zip(zip_path: Path, dest: Path) -> Path:
    import zipfile
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    return resolve_maps_root(dest)




def persist_scoring_assets(tar_path: Path, maps_path: Path, assets_out: Path) -> Dict:
    """Copy the compressed scoring assets into kernel output and extract beside them."""
    import shutil
    assets_out = Path(assets_out)
    assets_out.mkdir(parents=True, exist_ok=True)
    dest_tar = assets_out / ASSET_TAR
    dest_maps = assets_out / ASSET_MAPS
    tar_path, maps_path = Path(tar_path), Path(maps_path)
    if tar_path.resolve() != dest_tar.resolve():
        shutil.copy2(tar_path, dest_tar)
    if maps_path.resolve() != dest_maps.resolve():
        shutil.copy2(maps_path, dest_maps)
    cache_root = extract_metric_cache_tar(dest_tar, assets_out / "metric_cache_extract")
    rewrite_metric_cache_metadata(cache_root)
    maps_root = extract_maps_zip(dest_maps, assets_out / "maps_extract")
    try:
        cache_rel = str(cache_root.relative_to(assets_out))
    except ValueError:
        cache_rel = str(cache_root)
    try:
        maps_rel = str(maps_root.relative_to(assets_out))
    except ValueError:
        maps_rel = str(maps_root)
    man = {
        "metric_cache.tar": {"path": ASSET_TAR, "sha256": sha256_file(dest_tar), "bytes": int(dest_tar.stat().st_size)},
        "nuplan-maps-v1.1.zip": {"path": ASSET_MAPS, "sha256": sha256_file(dest_maps), "bytes": int(dest_maps.stat().st_size)},
        "cache_root": cache_rel,
        "maps_root": maps_rel,
    }
    write_json(assets_out / "ASSETS_MANIFEST.json", man)
    return {"assets_out": assets_out, "cache_root": cache_root, "maps_root": maps_root, "manifest": man}


def resolve_attached_assets(user_path=None, slug=None):
    """Find a packed or extracted scoring-asset bundle from a path or kernel slug."""
    candidates = []
    if user_path:
        candidates.append(Path(user_path))
    if slug:
        slug = str(slug).strip().strip("/")
        short = slug.split("/")[-1]
        for prefix in KAGGLE_INPUT_PREFIXES:
            candidates.append(Path(prefix) / slug)
            candidates.append(Path(prefix) / short)
            candidates.append(Path(prefix) / slug / "scoring_assets")
            candidates.append(Path(prefix) / short / "scoring_assets")
            candidates.append(Path(prefix) / slug / "job3" / "scoring_assets")
    last_err = None
    seen = set()
    for cand in candidates:
        cand = Path(cand)
        if cand in seen:
            continue
        seen.add(cand)
        if not cand.exists():
            continue
        try:
            return find_asset_bundle(cand)
        except FileNotFoundError as e:
            last_err = e
            continue
    raise FileNotFoundError(str(last_err) if last_err else "no attached scoring assets found")


def synthetic_job3_shards(n: int, seed: int, prefix: str = "smk",
                          n_tok: int = N_TOK, d_model: int = D_MODEL) -> dict:
    """Tiny cached-feature dict with the real shard keys, used only by the training smoke."""
    rng = np.random.default_rng(seed)
    tokens = rng.standard_normal((n, 3, n_tok, d_model)).astype(np.float16)
    status = np.zeros((n, 8), dtype=np.float32)
    for i in range(n):
        status[i, i % 3] = 1.0  # one-hot driving command in the first four entries
    gt = np.zeros((n, 8, 3), dtype=np.float32)
    for i in range(n):
        xs = np.linspace(0.0, 20.0 if i % 3 == 1 else 10.0, 8, dtype=np.float32)
        ys = np.linspace(0.0, 3.0 if i % 3 == 1 else 0.0, 8, dtype=np.float32)
        if i % 3 == 0:  # TURN: |heading| of the last pose >= 30 deg
            heading = np.linspace(0.0, float(np.deg2rad(45.0)), 8, dtype=np.float32)
        else:
            heading = np.zeros(8, dtype=np.float32)
        gt[i, :, 0] = xs
        gt[i, :, 1] = ys
        gt[i, :, 2] = heading
    data = {
        "tokens": tokens,
        "status": status,
        "gt": gt,
        "front_traj": gt.copy(),
        "ego_pose": np.stack([
            np.zeros(n, dtype=np.float32),
            np.zeros(n, dtype=np.float32),
            np.zeros(n, dtype=np.float32),
        ], axis=1),
        "token": np.array([f"{prefix}{i:016x}" for i in range(n)]),
        "log_name": np.array([f"log{i % 4}" for i in range(n)]),
        "map_location": np.array(["us-ma-boston"] * n),
    }
    if set(data) != set(SHARD_KEYS):
        raise RuntimeError(f"synthetic shards keys {sorted(data)} != {SHARD_KEYS}")
    return data


def default_smoke_scorer(traj):
    """Deterministic stand-in PDMS used only by the training smoke (not the official scorer)."""
    traj = np.asarray(traj, dtype=np.float64)
    ps = 89.0 + 0.01 * traj[:, -1, 0]
    return {
        "overall_pdms": float(np.mean(ps)),
        "n_scenes": int(len(ps)),
        "per_scene": ps,
        "components": {"NC": 1.0, "DAC": 1.0, "EP": 0.8, "TTC": 1.0, "C": 1.0},
    }


def run_training_smoke(core: PlannerCore, *, device: str, work: Path,
                       scorer=None, epochs: int = 1, lrs=(1e-3,), seed_cap: int = 1,
                       batch_size: int = 8, n_train: int = 16, n_val: int = 8,
                       n_nav: int = 16) -> dict:
    """LR selection (including the g_lr grid), one truncated-seed epoch per arm, score, decide, pack.

    Uses tiny synthetic shards in the real key format. Does not read metric-cache or map files.
    The planner is deep-copied inside train/build_model, so the caller's ``core`` is left intact.
    """
    work = Path(work)
    small = work / "small"
    small.mkdir(parents=True, exist_ok=True)
    scorer = scorer or default_smoke_scorer
    device = normalize_device(device)
    d_model = int(core._query_embedding.weight.shape[1])
    n_tok = int(getattr(core, "num_keyval", N_TOK + 1) - 1)
    train_data = synthetic_job3_shards(n_train, 1, "tr", n_tok=n_tok, d_model=d_model)
    val_data = synthetic_job3_shards(n_val, 2, "va", n_tok=n_tok, d_model=d_model)
    navtest = synthetic_job3_shards(n_nav, 3, "nt", n_tok=n_tok, d_model=d_model)
    probe, probe_params = build_model(core, TrainConfig(arm="A2", seed=0, device=device))
    probe.to(device)
    adapter_params = int(sum(p.numel() for p in probe_params))
    del probe
    histories = {}
    models = {}
    cfgs = {}
    smoke_lrs = []
    for arm in TRAIN_ARMS:
        base = TrainConfig(arm=arm, seed=0, epochs=epochs, batch_size=batch_size,
                           device=device, amp_bf16=False)
        lr_rep = select_lr(core, train_data, val_data, base, lrs=lrs, adapter_params=adapter_params)
        best_lr = lr_rep["best_lr"]
        best_g = float(lr_rep.get("best_gate_lr_mult", 1.0))
        write_json(small / f"lr_{arm}.json", {
            "best_lr": best_lr,
            "best_gate_lr_mult": best_g,
            "val_l1_by_lr": {str(k): v for k, v in lr_rep["val_l1_by_lr"].items()},
            "val_l1_by_hparams": lr_rep.get("val_l1_by_hparams"),
        })
        smoke_lrs.append({"arm": arm, "best_lr": best_lr, "best_gate_lr_mult": best_g,
                          "n_hparams": len(lr_rep.get("val_l1_by_hparams") or [])})
        histories[arm] = {}
        models[arm] = {}
        cfgs[arm] = {}
        for seed in SEEDS[arm][:seed_cap]:
            cfg = TrainConfig(arm=arm, seed=seed, lr=best_lr, gate_lr_mult=best_g,
                              epochs=epochs, batch_size=batch_size, device=device, amp_bf16=False)
            result = train(core, train_data, val_data, cfg, adapter_params=adapter_params)
            histories[arm][seed] = result["history"]
            models[arm][seed] = result["model"]
            cfgs[arm][seed] = cfg
    # A0 (untrained) and trained arms: predict on the host, then .cpu() before numpy (inside predict).
    cfg0 = TrainConfig(arm="A0", device=device)
    a0_model, _ = build_model(core, cfg0)
    a0_model.to(device)
    traj_a0 = predict(a0_model, navtest, cfg0, batch_size=batch_size)
    if not isinstance(traj_a0, np.ndarray):
        raise RuntimeError("predict must return a numpy array after moving tensors to CPU")
    scores = {"A0": {0: None}}
    a0_raw = dict(scorer(traj_a0))
    scores["A0"][0] = np.asarray(a0_raw["per_scene"], dtype=np.float64)
    metrics = {"A0": {"0": {"overall_pdms": float(np.mean(scores["A0"][0])), "n_scenes": n_nav}}}
    for arm in TRAIN_ARMS:
        scores[arm] = {}
        metrics[arm] = {}
        for seed, model in models[arm].items():
            traj = predict(model, navtest, cfgs[arm][seed], batch_size=batch_size)
            raw = dict(scorer(traj))
            ps = np.asarray(raw["per_scene"], dtype=np.float64)
            if len(ps) != n_nav:
                raise RuntimeError(f"{arm} seed {seed} per-scene length {len(ps)} != {n_nav}")
            scores[arm][seed] = ps
            metrics[arm][str(seed)] = {"overall_pdms": float(np.mean(ps)), "n_scenes": n_nav}
    labels = label_scenes(navtest["gt"])
    decision = decide(scores, np.asarray(labels), validity={"V0": True, "V2": True})
    analysis = attach_analysis(scores, np.asarray(labels), navtest, train_data, decision)
    decision = annotate_a5_status(analysis["decision"], scores)
    analysis["decision"] = decision
    write_label_outputs(small, analysis)
    write_json(small / "predicted_effects.json", decision["predicted_effects"])
    write_json(small / "bootstrap_G.json", decision["bootstrap_G"])
    write_json(small / "stratified.json", decision["stratified"])
    write_json(small / "metrics.json", {"metrics": metrics, "decision": decision})
    write_json(small / "decision.json", decision)
    np.savez(small / "scores_pdms.npz",
             **{f"{arm}_{seed}": np.asarray(scores[arm][seed], dtype=np.float32)
                for arm in scores for seed in scores[arm]})
    dest = work / "small_outputs.tar.gz"
    pack_small(small, [p.name for p in small.iterdir() if p.is_file()], dest)
    return {
        "pass": True,
        "device": str(device),
        "arms": list(TRAIN_ARMS),
        "lrs_tried": [float(x) for x in lrs],
        "g_lr_grid_arms": ["A2", "A3", "A4"],
        "lr_reports": smoke_lrs,
        "seed_cap": seed_cap,
        "epochs": epochs,
        "n_train": n_train,
        "n_val": n_val,
        "n_nav": n_nav,
        "verdict": decision.get("verdict"),
        "tarball": str(dest),
        "tarball_exists": dest.is_file(),
    }


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--scratch", default="/tmp/ic041_scratch")
    ap.add_argument("--drivejepa-dir", default=None)
    ap.add_argument("--navsim-dir", default=None)
    ap.add_argument("--navtest-features", default=None,
                    help="directory of v5 navtest feature shards (attached kernel output)")
    ap.add_argument("--train-features", default=None,
                    help="directory of job-1 train/val feature shards (attached kernel output)")
    ap.add_argument("--checkpoint-path", default=None)
    ap.add_argument("--metric-cache-url", default=METRIC_CACHE_URL)
    ap.add_argument("--maps-url", default=MAPS_URL)
    ap.add_argument("--stream-limit-bytes", type=int, default=None)
    ap.add_argument("--stream-limit-gb", type=float, default=None)
    ap.add_argument("--session-seconds", type=int, default=9 * 3600)
    ap.add_argument("--reserve-seconds", type=int, default=1800)
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--assert-head", default=None,
                    help="must equal the final pushed cpu-agent commit (git rev-parse HEAD)")
    ap.add_argument("--navtest-kernel-slug", default=None,
                    help="Kaggle kernel slug of the v5 extraction output (filled by the operator; logged in run_meta)")
    ap.add_argument("--train-kernel-slug", default=None,
                    help="Kaggle kernel slug of the job 1 extraction output (filled by the operator; logged in run_meta)")
    ap.add_argument("--maps-sha256", default=None,
                    help="optional pinned SHA-256 of nuplan-maps-v1.1.zip; overrides a manifest pin if set")
    ap.add_argument("--metric-cache-dir", default=None, help="extracted metric_cache root, if already unpacked")
    ap.add_argument("--maps-dir", default=None, help="extracted NUPLAN_MAPS_ROOT, if already unpacked")
    ap.add_argument("--ic041-dir", default=None)
    ap.add_argument("--skip-stream", action="store_true",
                    help="testing only: do not download scoring assets")
    ap.add_argument("--skip-env-gate", action="store_true",
                    help="testing only: do not import the official scorer chain before the stream")
    ap.add_argument("--skip-smoke", action="store_true",
                    help="testing only: do not run the pre-stream training smoke")
    ap.add_argument("--cpu-smoke", action="store_true",
                    help="run only the pre-stream training smoke and exit (0 bytes billed)")
    ap.add_argument("--allow-cpu", action="store_true",
                    help="permit a CPU device; cache and merge sessions do not need a GPU "
                         "and do not require this flag")
    ap.add_argument("--session", default="all", choices=("all", "cache", "train", "score", "merge"),
                    help="all=legacy one-shot; cache=pack scoring assets; train=adapters only; "
                         "score=score a fixed run list from saved checkpoints; merge=CPU decision")
    ap.add_argument("--score-runs", default=None,
                    help="S1, S2, S2A4, all, or a comma list such as A1:0,A1:1,A2:0-4")
    ap.add_argument("--checkpoint-out", default=None, help="directory for trained arm checkpoints (session T)")
    ap.add_argument("--checkpoint-dir", default=None, help="directory or kernel output that holds those checkpoints")
    ap.add_argument("--resume-checkpoints", action="store_true", default=True,
                    help="session train (default): skip arm×seed runs whose checkpoint is reusable "
                         "(expected-sha pin, matching manifest, or a complete loadable .pt); "
                         "merge the manifest and train only the rest")
    ap.add_argument("--no-resume-checkpoints", action="store_false", dest="resume_checkpoints",
                    help="retrain every arm × seed even if a checkpoint already exists")
    ap.add_argument("--expected-ckpt-sha", default=None,
                    help="sha256sum-style file of known-good ARM_seedN.pt digests; preferred over a stale manifest")
    ap.add_argument("--assets-out", default=None, help="directory to pack metric_cache.tar and maps for later attach")
    ap.add_argument("--assets-dir", default=None, help="attached kernel output that already holds those assets")
    ap.add_argument("--assets-kernel-slug", default=None,
                    help="optional Kaggle kernel slug of the cache-prep output, searched under /kaggle/input")
    ap.add_argument("--score-workers", type=int, default=0,
                    help="thread workers for official PDM rows; 0 or 1 is serial. Token order is preserved.")
    ap.add_argument("--score-seconds-estimate", type=int, default=SCORE_SECONDS_ESTIMATE,
                    help="per-run scoring wall used by the session time guard (v5 V2 measured 1405 s)")
    ap.add_argument("--score-inputs", default=None,
                    help="comma-separated directories of flushed score files for --session merge")
    ap.add_argument("--allow-stream", action="store_true",
                    help="permit a scoring session to stream assets; default is to attach them or stop")
    return ap.parse_args(argv)




def _stream_scoring_assets(args, *, scratch, cap, bill, stream_hook, small, stop, log, flush, status):
    """Download metric_cache.tar and the maps zip under the stream cap. Returns (streamed, paths, err_rc).

    ``bill["streamed"]`` is this session's billed total. ``bill["prior"]`` is
    bytes already billed by an attached cache session and counts against the cap.
    """
    assets = [
        ("metric_cache.tar", args.metric_cache_url, METRIC_CACHE_BYTES, METRIC_CACHE_SHA256),
        ("nuplan-maps-v1.1.zip", args.maps_url, MAPS_BYTES, None),
    ]
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    asset_paths = {}
    if stream_hook is None:
        stream_hook = make_job3_stream_hook(cap)
    prior = int(bill.get("prior") or 0)
    streamed = int(bill.get("streamed") or 0)

    def _commit():
        bill["streamed"] = streamed

    for i, (name, url, size, sha) in enumerate(assets):
        reserved_after = sum(assets[j][2] for j in range(i + 1, len(assets)))
        against = prior + streamed
        if not stream_allows(against, size + reserved_after, cap):
            _commit()
            return streamed, asset_paths, stop("stopped:stream_limit",
                        f"{name} {size} B would bring the stream from {against} "
                        f"(prior {prior} B already billed, this session {streamed} B) "
                        f"to {against + size}, over the {cap} byte cap", 1)
        dest = scratch / name
        try:
            billed = _call_stream_hook(stream_hook, url, dest, size, sha,
                                       already_streamed=against, reserved_after=reserved_after)
            streamed += int(billed)
            _commit()
        except StreamLimitExceeded as e:
            streamed += int(e.billed)
            _commit()
            return streamed, asset_paths, stop("stopped:stream_limit",
                f"{name}: {e} (billed {e.billed} B on failed attempts; "
                f"this session {streamed} B, prior {prior} B)", 1)
        except CurlError as e:
            extra = int((e.info or {}).get("bytes") or 0)
            streamed += extra
            _commit()
            return streamed, asset_paths, stop("stopped:stream_verify",
                f"{name} failed verification after billed attempts ({extra} B this asset, "
                f"this session {streamed} B, prior {prior} B): {e}", 1)
        if prior + streamed > cap:
            _commit()
            return streamed, asset_paths, stop("stopped:stream_limit",
                f"streaming {name} brought the total to {prior + streamed} B "
                f"(prior {prior} B, this session {streamed} B), over the {cap} byte cap", 1)
        if dest.is_file():
            got = sha256_file(dest)
            if name.startswith("nuplan-maps"):
                (small / "maps_sha256.txt").write_text(f"{got}  {name}\n")
                pin = args.maps_sha256 or load_maps_pin_from_repo(REPO)
                log(f"maps sha256={got} pin={pin}")
                if pin and got != pin:
                    return streamed, asset_paths, stop("stopped:maps_hash",
                                f"{name} SHA-256 {got} != pinned {pin}", 1)
            elif sha:
                if got != sha:
                    return streamed, asset_paths, stop("stopped:asset_hash", f"{name} SHA-256 {got} != {sha}", 1)
        asset_paths[name] = str(dest)
        log(f"streamed {name} billed_total={streamed}" + (f" prior={prior}" if prior else ""))
        flush()
    return streamed, asset_paths, None


def _run_cache_session(args, *, work, small, scratch, cap, bill, stream_hook,
                       t_start, status, stop, log, flush, device) -> int:
    """Session C: stream scoring assets once, pack them under --assets-out, do not train."""
    if getattr(args, "skip_stream", False):
        return stop("stopped:assets_missing", "cache session cannot run with --skip-stream", 1)
    streamed, asset_paths, err = _stream_scoring_assets(
        args, scratch=scratch, cap=cap, bill=bill, stream_hook=stream_hook,
        small=small, stop=stop, log=log, flush=flush, status=status,
    )
    bill["streamed"] = streamed
    # stop() already packed and flushed with the updated bill
    if err is not None:
        return err
    assets_out = Path(args.assets_out) if args.assets_out else (work / "scoring_assets")
    packed = persist_scoring_assets(Path(asset_paths["metric_cache.tar"]),
                                    Path(asset_paths["nuplan-maps-v1.1.zip"]), assets_out)
    write_json(small / "assets_manifest.json", packed["manifest"])
    (small / "maps_sha256.txt").write_text(
        f"{packed['manifest']['nuplan-maps-v1.1.zip']['sha256']}  {ASSET_MAPS}\n"
    )
    status["phases_done"].append("scoring_assets")
    log(f"packed scoring assets under {assets_out} cache={packed['cache_root']} maps={packed['maps_root']}")
    flush(final="cache_complete")
    pack_small(small, [p.name for p in small.iterdir() if p.is_file()], work / "small_outputs.tar.gz")
    return 0


def _run_merge_session(args, *, work, small, status, streamed, cap, stop, log, flush, pack) -> int:
    """CPU merge: union of flushed per-run scores + labels, then the frozen decision rule."""
    dirs = [Path(x.strip()) for x in str(getattr(args, "score_inputs", None) or "").split(",") if x.strip()]
    if work is not None:
        dirs.append(Path(work))
    dirs = [d for d in dirs if d.exists()]
    if not dirs:
        return stop("stopped:merge_inputs", "--score-inputs must name directories of flushed Job 3 scores", 1)
    log(f"merge inputs: {', '.join(str(d) for d in dirs)}")
    # Section 10 needs A0, A1/A1b, A2 and A4. A3 feeds only P5 and may be partial.
    # A5 is optional (P4 only).
    runs = [r for r in decision_runs(SEEDS) if r[0] != "A3"]
    try:
        scores, metrics, found = collect_scores(dirs, runs)
    except FileNotFoundError as e:
        return stop("stopped:merge_incomplete", str(e), 1)
    a3_expected = [("A3", int(s)) for s in SEEDS["A3"]]
    a3_scored = []
    for arm, seed in a3_expected:
        rec = ps = None
        for d in dirs:
            try:
                rec, ps = load_run_score(d, arm, seed)
                break
            except FileNotFoundError:
                continue
        if rec is None or ps is None:
            continue
        scores.setdefault(arm, {})[int(seed)] = ps
        metrics.setdefault(arm, {})[str(int(seed))] = {
            "overall_pdms": float(rec.get("overall_pdms", float(np.mean(ps)))),
            "n_scenes": int(rec.get("n_scenes", len(ps))),
            "components": rec.get("components"),
        }
        found.append((arm, seed))
        a3_scored.append(int(seed))
    if len(a3_scored) == len(a3_expected):
        log(f"merge includes A3 seeds {a3_scored}")
    elif a3_scored:
        log(f"merge includes partial A3 seeds {a3_scored} of {[s for _, s in a3_expected]}; "
            "P5 is provisional; section 10 rule does not use A3")
    else:
        log("merge: A3 not scored; P5 is not evaluated; section 10 rule does not use A3")
    a5_runs = [("A5", int(s)) for s in SEEDS["A5"]]
    a5_ok = []
    a5_partial = []
    for arm, seed in a5_runs:
        rec = ps = None
        for d in dirs:
            try:
                rec, ps = load_run_score(d, arm, seed)
                break
            except FileNotFoundError:
                continue
        if rec is None or ps is None:
            a5_partial.append((arm, seed))
            continue
        a5_ok.append((arm, seed, rec, ps))
    if a5_ok and not a5_partial:
        for arm, seed, rec, ps in a5_ok:
            scores.setdefault(arm, {})[int(seed)] = ps
            metrics.setdefault(arm, {})[str(int(seed))] = {
                "overall_pdms": float(rec.get("overall_pdms", float(np.mean(ps)))),
                "n_scenes": int(rec.get("n_scenes", len(ps))),
                "components": rec.get("components"),
            }
            found.append((arm, seed))
        log(f"merge includes A5 ({len(a5_ok)} seeds)")
    else:
        log("merge: A5 not run; section 10 rule does not use A5; P4 is not evaluated")
    try:
        label_rows, label_path = load_label_rows(dirs[0] if len(dirs) == 1 else Path("."))
    except FileNotFoundError:
        label_rows, label_path = None, None
        for d in dirs:
            try:
                label_rows, label_path = load_label_rows(d)
                break
            except FileNotFoundError:
                continue
        if label_rows is None:
            return stop("stopped:merge_labels", "navtest_stratum_labels.csv not found in merge inputs", 1)
    log(f"merge labels from {label_path} n={len(label_rows)}")
    v0_pass = v2_pass = None
    for d in dirs:
        for cand in (Path(d) / "validity.json", Path(d) / "small" / "validity.json"):
            if cand.is_file():
                doc = json.loads(cand.read_text())
                if doc.get("V0") is not None:
                    v0_pass = bool(doc["V0"]) if v0_pass is not False else False
                if doc.get("V2") is not None:
                    v2_pass = bool(doc["V2"]) if v2_pass is not False else False
        for cand in (Path(d) / "v2.json", Path(d) / "small" / "v2.json"):
            if cand.is_file() and v2_pass is None:
                doc = json.loads(cand.read_text())
                if "pass" in doc:
                    v2_pass = bool(doc["pass"])
                    write_json(small / "v2.json", doc)
    if v0_pass is None:
        v0_pass = True  # train session recorded V0; merge still requires V2 from a scoring session
    labels = np.asarray([r["label"] for r in label_rows])
    if len(labels) != len(scores["A0"][0]):
        return stop("stopped:merge_shape",
                    f"label rows {len(labels)} != A0 scores {len(scores['A0'][0])}", 1)
    decision = decide(scores, labels, validity={"V0": v0_pass, "V2": v2_pass})
    analysis = attach_analysis_from_label_rows(scores, label_rows, decision)
    decision = annotate_a5_status(analysis["decision"], scores)
    decision = annotate_a3_status(decision, scores, expected_seeds=SEEDS["A3"])
    analysis["decision"] = decision
    write_label_outputs(small, analysis)
    write_json(small / "predicted_effects.json", decision["predicted_effects"])
    write_json(small / "bootstrap_G.json", decision["bootstrap_G"])
    write_json(small / "stratified.json", decision["stratified"])
    write_json(small / "metrics.json", {"metrics": metrics, "decision": decision})
    write_json(small / "decision.json", decision)
    np.savez(small / "scores_pdms.npz",
             **{f"{arm}_{seed}": np.asarray(scores[arm][seed], dtype=np.float32)
                for arm in scores for seed in scores[arm]})
    write_json(small / "validity.json", {"V0": v0_pass, "V2": v2_pass,
                                         "gate": gate_before_training(v0_pass, v2_pass)})
    status["phases_done"].append("decide")
    log(f"merge complete verdict={decision.get('verdict')} n_runs={len(found)} "
        f"A5={decision.get('A5_status')}")
    flush(final="complete")
    pack()
    return 0


def run(args, *, scorer: Optional[Callable] = None, stream_hook: Optional[Callable] = None,

        labels: Optional[np.ndarray] = None, stop_after: Optional[str] = None,
        core: Optional[PlannerCore] = None, expected_scenes: int = V2_N_SCENES,
        check_ckpt: bool = True, n_v0: int = 256,
        v0_override: Optional[Dict] = None,
        env_gate: Optional[Callable] = None,
        training_smoke: Optional[Callable] = None) -> int:
    """Orchestrate Job 3. ``stream_hook(url, dest, size, sha)`` bills bytes or downloads.

    ``scorer(traj) -> {overall_pdms, n_scenes, components?, per_scene?}`` scores A0 (and later
    trained arms) on full navtest. Tests inject a synthetic scorer and may pass a
    pre-built ``core`` and a smaller ``expected_scenes``. The production CLI leaves
    both at their defaults (released checkpoint, 12,146 navtest scenes).
    """
    work = Path(args.work)
    small = work / "small"
    small.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    cap = resolve_stream_limit_bytes(getattr(args, "stream_limit_gb", None),
                                     getattr(args, "stream_limit_bytes", None))
    bill = {"streamed": 0, "prior": 0}
    official = False
    navtest_slug = None
    train_slug = None
    want = None
    cache_root = None
    maps_root = None
    status = {"final": "running", "phases_done": [], "streamed_bytes": 0,
              "prior_streamed_bytes": 0, "extraction_stop": None}

    def flush(final=None, stop=None):
        if final:
            status["final"] = final
        if stop is not None:
            status["extraction_stop"] = stop
        status["streamed_bytes"] = int(bill["streamed"])
        status["prior_streamed_bytes"] = int(bill["prior"])
        status["elapsed_sec"] = time.time() - t_start
        write_json(small / "status.json", status)
        (small / "status.txt").write_text(
            f"final={status['final']} streamed_bytes={bill['streamed']} "
            f"prior_streamed_bytes={bill['prior']} extraction_stop={status['extraction_stop']}\n"
        )

    def stop(final, msg, rc):
        status["message"] = msg
        flush(final=final, stop=final)
        (small / "log.txt").write_text((small / "log.txt").read_text() + msg + "\n" if (small / "log.txt").exists() else msg + "\n")
        pack_small(small, [p.name for p in small.iterdir() if p.is_file()], work / "small_outputs.tar.gz")
        return rc

    log_lines: List[str] = []

    def log(msg: str):
        log_lines.append(msg)
        print(msg, flush=True)
        (small / "log.txt").write_text("\n".join(log_lines) + "\n")

    try:
        # HEAD pin
        ic041_dir = Path(args.ic041_dir) if args.ic041_dir else REPO
        head = None
        try:
            import subprocess
            head = subprocess.check_output(["git", "-C", str(ic041_dir), "rev-parse", "HEAD"], text=True).strip()
        except Exception as e:
            head = None
            log(f"git rev-parse failed: {e}")
        want = args.assert_head or JOB3_HEAD
        if not args.allow_cpu:
            if not want:
                return stop("stopped:head_pin",
                            "--assert-head must be passed and must equal the final pushed cpu-agent commit "
                            f"(git rev-parse HEAD is {head})", 1)
        if want:
            if head != want:
                return stop("stopped:head_mismatch",
                            f"ic041 HEAD {head} does not match asserted {want}", 1)
        session_mode = getattr(args, "session", "all") or "all"
        navtest_slug = getattr(args, "navtest_kernel_slug", None)
        train_slug = getattr(args, "train_kernel_slug", None)
        if session_mode not in ("cache", "merge") and not args.allow_cpu and (not navtest_slug or not train_slug):
            return stop("stopped:kernel_slug",
                        "--navtest-kernel-slug and --train-kernel-slug must be filled in "
                        "(Kaggle kernel slugs of the v5 and job 1 extraction outputs) and are written to run_meta", 1)
        log(f"ic041 HEAD={head} asserted={want} stream_cap={cap}")
        log(f"inputs navtest_kernel_slug={navtest_slug} train_kernel_slug={train_slug}")
        write_json(small / "run_meta.json", {
            "git": {"ic041_repo": head, "asserted_head": want or None},
            "inputs": {
                "navtest_kernel_slug": navtest_slug,
                "train_kernel_slug": train_slug,
                "navtest_features": str(args.navtest_features) if args.navtest_features else None,
                "train_features": str(args.train_features) if args.train_features else None,
                "checkpoint_path": str(args.checkpoint_path) if args.checkpoint_path else None,
                "session": session_mode,
            },
            "stream_limit_bytes": cap,
        })

        if session_mode == "merge":
            return _run_merge_session(args, work=work, small=small, status=status,
                                      streamed=bill["streamed"], cap=cap, stop=stop, log=log, flush=flush,
                                      pack=lambda: pack_small(small, [p.name for p in small.iterdir() if p.is_file()],
                                                              work / "small_outputs.tar.gz"))

        # Resolve and verify both feature dirs and SHA256SUMS before any scoring-asset stream,
        # so a missing or ambiguous mount bills 0 bytes.
        nav_dir = train_dir = None
        nav_man = train_man = None
        if session_mode != "cache":
            try:
                if not args.navtest_features or not args.train_features:
                    return stop("stopped:features_missing",
                                "--navtest-features and --train-features are required for this session", 1)
                nav_dir = resolve_feature_dir(args.navtest_features, navtest_slug, "navtest")
                train_dir = resolve_feature_dir(args.train_features, train_slug, "train")
                nav_man = verify_shard_manifest(nav_dir, NAVTEST_FEATURE_GLOBS)
                train_man = verify_shard_manifest(train_dir, TRAIN_FEATURE_GLOBS)
            except ValueError as e:
                if "ambiguous" in str(e).lower():
                    return stop("stopped:features_ambiguous", str(e), 1)
                return stop("stopped:features_missing", str(e), 1)
            except FileNotFoundError as e:
                return stop("stopped:features_missing", str(e), 1)
            log(f"navtest feature dir={nav_dir}")
            log(f"train feature dir={train_dir}")
            if nav_man:
                log(f"navtest shard manifest checked {nav_man['n_shards']} shards from {nav_man['manifest']}")
            if train_man:
                log(f"train shard manifest checked {train_man['n_shards']} shards from {train_man['manifest']}")

        ckpt = Path(args.checkpoint_path) if args.checkpoint_path else None
        ckpt_hash = None
        if session_mode == "cache":
            check_ckpt = False
        if check_ckpt:
            if ckpt is None or not ckpt.is_file():
                return stop("stopped:ckpt_missing", f"checkpoint missing: {ckpt}", 1)
            ckpt_hash = sha256_file(ckpt)
            (small / "ckpt_sha256.txt").write_text(f"{ckpt_hash}  {ckpt.name}\n")
            if ckpt_hash != CKPT_SHA256:
                return stop("stopped:ckpt_hash", f"checkpoint SHA-256 {ckpt_hash} != {CKPT_SHA256}", 1)
            log("checkpoint hash matches CHECKSUMS.md (attached, not streamed)")
        else:
            log("checkpoint hash check skipped (injected core in tests)")

        device = normalize_device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        needs_gpu = session_mode not in ("cache", "merge")
        if device.type == "cpu" and not args.allow_cpu and needs_gpu:
            return stop("stopped:no_gpu", "no GPU visible and --allow-cpu was not set", 1)
        log(f"device={device} session_seconds={args.session_seconds}")

        # Env gate: official import chain + synthetic construction, before any stream.
        # Cache, train, score, and the one-shot path all run it; merge returns earlier.
        if not getattr(args, "skip_env_gate", False):
            try:
                if env_gate is not None:
                    env_rep = env_gate()
                else:
                    req = env_gate_requirement_error(args.drivejepa_dir, args.navsim_dir)
                    if req:
                        raise PDMScoreError(req)
                    dj = Path(args.drivejepa_dir) if args.drivejepa_dir else None
                    env_rep = run_env_gate(dj)
                if not isinstance(env_rep, dict):
                    env_rep = {"pass": True, "result": env_rep}
                env_rep.setdefault("pass", True)
                write_json(small / "env_gate.json", env_rep)
                status["phases_done"].append("env")
                log("env gate passed")
                flush()
            except Exception as e:
                tb = traceback.format_exc()
                write_json(small / "env_gate.json", {"pass": False, "reason": str(e), "traceback": tb})
                log(tb)
                return stop("stopped:env", f"env gate failed before any stream: {e}", 1)
        else:
            log("skip-env-gate set (tests only); official scorer env was not imported")

        if session_mode == "cache":
            return _run_cache_session(args, work=work, small=small, scratch=Path(args.scratch),
                                      cap=cap, bill=bill, stream_hook=stream_hook,
                                      t_start=t_start, status=status, stop=stop, log=log, flush=flush,
                                      device=device)

        if time.time() - t_start > args.session_seconds - args.reserve_seconds:
            return stop("stopped:session",
                        "session budget exhausted before V0; do not restart in a new session that re-streams billed assets", 1)

        if core is None:
            core = _load_core_from_ckpt(ckpt)
        core.to(device)

        # Training-path smoke (LR selection including g_lr, one truncated-seed epoch per arm,
        # mocked PDM export, verdict/analysis, tarball). Runs on the job device with tiny
        # synthetic shards so a crash in training code is stopped:smoke with 0 bytes billed.
        if not getattr(args, "skip_smoke", False):
            try:
                if training_smoke is not None:
                    smoke_rep = training_smoke()
                else:
                    smoke_rep = run_training_smoke(core, device=device, work=work / "smoke")
                if not isinstance(smoke_rep, dict):
                    smoke_rep = {"pass": True, "result": smoke_rep}
                smoke_rep.setdefault("pass", True)
                write_json(small / "training_smoke.json", smoke_rep)
                status["phases_done"].append("smoke")
                log("training smoke passed")
                flush()
            except Exception as e:
                tb = traceback.format_exc()
                write_json(small / "training_smoke.json", {"pass": False, "reason": str(e), "traceback": tb})
                log(tb)
                return stop("stopped:smoke", f"training smoke failed before any stream: {e}", 1)
        else:
            log("skip-smoke set (tests only); training-path smoke was not run")
        if getattr(args, "cpu_smoke", False) and not getattr(args, "skip_smoke", False):
            log("cpu-smoke only: stopping before the scoring-asset stream")
            flush(final="smoke_passed", stop=None)
            pack_small(small, [p.name for p in small.iterdir() if p.is_file()], work / "small_outputs.tar.gz")
            return 0

        # Load attached features already resolved and verified (never copied off the host; never committed).
        # V0 needs only these features and the checkpoint, not the scoring assets, so it runs before the stream.
        navtest = load_shards(str(nav_dir / NAVTEST_FEATURE_GLOBS[0]))
        n_nav = len(navtest["status"])
        log(f"navtest scenes loaded: {n_nav}")

        # ----- V0 (before the stream and before the navtest scene-count stop) -----
        try:
            v0 = v0_override if v0_override is not None else run_v0(core, navtest, device=device, n_scenes=n_v0)
        except ValueError as e:
            write_json(small / "v0.json", {"pass": False, "reason": str(e), "n_scenes": n_nav, "expected_scenes": n_v0})
            return stop("stopped:V0", f"V0 could not run: {e}", 1)
        write_json(small / "v0.json", v0)
        status["phases_done"].append("V0")
        log(f"V0 pass={v0['pass']} max_abs_A2={v0['max_abs_diff_a2']} max_abs_A3={v0['max_abs_diff_a3']}")
        flush()
        if stop_after == "V0" or not v0["pass"]:
            gate = gate_before_training(v0["pass"], None if stop_after == "V0" else False)
            write_json(small / "validity.json", {"V0": v0["pass"], "V2": None, "gate": gate})
            pack_small(small, [p.name for p in small.iterdir() if p.is_file()], work / "small_outputs.tar.gz")
            if not v0["pass"]:
                return stop("stopped:V0", f"V0 failed: {v0['reason']}", 1)
            return 0

        # Wrong scene count is a V2 failure, not a V0 skip: V0 has already run. Stop before the stream.
        if n_nav != expected_scenes:
            v2 = v2_report(float("nan"), n_nav, expected_scenes=expected_scenes)
            write_json(small / "v2.json", v2)
            write_json(small / "validity.json", {"V0": v0["pass"], "V2": False, "gate": gate_before_training(v0["pass"], False)})
            return stop("stopped:V2", f"navtest feature count {n_nav} != {expected_scenes}", 1)

        # Scoring assets: attach a packed kernel output (preferred) or stream once.
        scratch = Path(args.scratch)
        scratch.mkdir(parents=True, exist_ok=True)
        asset_paths = {}
        want_stream = (not args.skip_stream) and session_mode != "train"
        attached = None
        if args.assets_dir or args.assets_kernel_slug or session_mode == "score":
            try:
                attached = resolve_attached_assets(args.assets_dir, args.assets_kernel_slug)
            except FileNotFoundError as e:
                if session_mode == "score" and not getattr(args, "allow_stream", False) and not args.skip_stream:
                    return stop("stopped:assets_missing",
                                "score session must attach packed metric cache and maps "
                                f"(re-stream is refused unless --allow-stream): {e}", 1)
                log(f"no attached scoring assets ({e})")
        if attached:
            log(f"attached scoring assets from {attached['root']}")
            bill["prior"] = prior_billed_bytes(
                Path(args.assets_dir) if args.assets_dir else attached.get("root"),
                attached,
            )
            if bill["prior"]:
                log(f"attached cache session already billed {bill['prior']} B; "
                    f"this counts against the {cap} byte cap")
            flush()
            want_stream = False
            if session_mode == "train":
                # Train does not score or extract; the attach is only for cap accounting.
                log("train session: attached assets used only to count prior billed bytes; V2 is scored later")
            else:
                if attached.get("cache_root") is not None:
                    cache_root = Path(attached["cache_root"])
                elif attached.get("metric_cache_tar") is not None:
                    cache_root = extract_metric_cache_tar(Path(attached["metric_cache_tar"]),
                                                          scratch / "metric_cache_extract")
                else:
                    cache_root = Path(args.metric_cache_dir) if args.metric_cache_dir else None
                if attached.get("maps_root") is not None:
                    maps_root = Path(attached["maps_root"])
                elif attached.get("maps_zip") is not None:
                    maps_root = extract_maps_zip(Path(attached["maps_zip"]), scratch / "maps_extract")
                else:
                    maps_root = Path(args.maps_dir) if args.maps_dir else None
                if cache_root is not None:
                    rewrite_metric_cache_metadata(cache_root)
                if attached.get("maps_zip") and Path(attached["maps_zip"]).is_file():
                    got = sha256_file(Path(attached["maps_zip"]))
                    (small / "maps_sha256.txt").write_text(f"{got}  {ASSET_MAPS}\n")
                    pin = args.maps_sha256 or load_maps_pin_from_repo(REPO)
                    log(f"maps sha256={got} pin={pin}")
                    if pin and got != pin:
                        return stop("stopped:maps_hash", f"{ASSET_MAPS} SHA-256 {got} != pinned {pin}", 1)
                log(f"using attached metric_cache={cache_root} maps_root={maps_root}")
                status["phases_done"].append("scoring_assets")
                flush()
        elif want_stream:
            if stream_hook is None:
                stream_hook = make_job3_stream_hook(cap)
            streamed, asset_paths, err = _stream_scoring_assets(
                args, scratch=scratch, cap=cap, bill=bill, stream_hook=stream_hook,
                small=small, stop=stop, log=log, flush=flush, status=status,
            )
            if err is not None:
                return err
            cache_root = Path(args.metric_cache_dir) if args.metric_cache_dir else extract_metric_cache_tar(
                Path(asset_paths["metric_cache.tar"]), scratch / "metric_cache_extract")
            rewrite_metric_cache_metadata(cache_root)
            maps_root = Path(args.maps_dir) if args.maps_dir else extract_maps_zip(
                Path(asset_paths["nuplan-maps-v1.1.zip"]), scratch / "maps_extract")
            log(f"extracted metric_cache={cache_root} maps_root={maps_root}")
            status["phases_done"].append("scoring_assets")
            flush()
            if args.assets_out:
                packed = persist_scoring_assets(Path(asset_paths["metric_cache.tar"]),
                                                Path(asset_paths["nuplan-maps-v1.1.zip"]),
                                                Path(args.assets_out))
                write_json(small / "assets_manifest.json", packed["manifest"])
                log(f"packed scoring assets under {args.assets_out}")
        else:
            log("scoring assets were not downloaded in this session")
            cache_root = Path(args.metric_cache_dir) if args.metric_cache_dir else None
            maps_root = Path(args.maps_dir) if args.maps_dir else None

        if session_mode == "train":
            write_json(small / "validity.json", {"V0": True, "V2": None,
                                                "gate": {"proceed": True, "verdict": None,
                                                         "reason": "train session: V0 passed; V2 is scored in a later session"}})
            flush()
            # Training continues below; V2 and official scoring are deferred.
            v2 = None
            traj_a0 = None
            a0_raw = None
            tokens = [str(x) for x in np.asarray(navtest["token"]).tolist()]
            cfg0 = TrainConfig(arm="A0", device=device)
            a0_model, _ = build_model(core, cfg0)
            a0_model.to(device)
        else:
          pass  # V2 block follows unchanged after this replacement's end marker

        if session_mode != "train":
            if time.time() - t_start > args.session_seconds - args.reserve_seconds:
                return stop("stopped:session",
                            "session budget exhausted before V2; do not silently restart", 1)

            # ----- preflight, then V2 (A0 PDMS on full navtest) -----
            cfg0 = TrainConfig(arm="A0", device=device)
            a0_model, _ = build_model(core, cfg0)
            a0_model.to(device)
            traj_a0 = predict(a0_model, navtest, cfg0)
            tokens = [str(x) for x in np.asarray(navtest["token"]).tolist()]
            official = False
            prior_v2 = None
            if (small / "v2.json").is_file():
                try:
                    prior_v2 = json.loads((small / "v2.json").read_text())
                except json.JSONDecodeError:
                    prior_v2 = None
            resume_v2 = (
                isinstance(prior_v2, dict)
                and prior_v2.get("pass") is True
                and int(prior_v2.get("n_scenes") or 0) == int(expected_scenes)
            )
            if scorer is None:
                if cache_root is None or maps_root is None or not args.drivejepa_dir:
                    return stop("stopped:scorer_paths",
                                "official PDM scoring needs the extracted metric cache, the maps root, "
                                "and --drivejepa-dir (navsim_v1); a stand-in is not used on the Job 3 host", 1)
                try:
                    scorer = make_official_scorer(
                        tokens, cache_root=cache_root, maps_root=maps_root,
                        drivejepa_dir=Path(args.drivejepa_dir), expected_scenes=expected_scenes,
                    )
                    official = True
                except PDMScoreError as e:
                    return stop("stopped:scorer_import", f"official PDM scorer could not be built: {e}", 1)
                if not resume_v2:
                    try:
                        pre = preflight_official_scorer(
                            traj_a0, tokens, cache_root=cache_root, maps_root=maps_root,
                            drivejepa_dir=Path(args.drivejepa_dir), n=min(PREFLIGHT_N, expected_scenes),
                        )
                        write_json(small / "scorer_preflight.json", {
                            "n_scenes": pre["n_scenes"], "overall_pdms": pre["overall_pdms"],
                            "tokens": pre.get("tokens"),
                        })
                        log(f"scorer preflight pass n={pre['n_scenes']} pdms={pre['overall_pdms']}")
                        status["phases_done"].append("scorer_preflight")
                        flush()
                    except PDMScoreError as e:
                        write_json(small / "scorer_preflight.json", {"pass": False, "reason": str(e)})
                        return stop("stopped:scorer_preflight",
                                    f"official PDM preflight failed before V2: {e}", 1)
            if resume_v2:
                v2 = prior_v2
                log(f"resumed V2 from v2.json pdms={v2.get('overall_pdms')}")
                if "V2" not in status["phases_done"]:
                    status["phases_done"].append("V2")
                gate = gate_before_training(True, True)
                write_json(small / "validity.json", {"V0": True, "V2": True, "gate": gate})
                flush()
            else:
                try:
                    v2 = run_v2(traj_a0, scorer, expected_scenes=expected_scenes)
                except Exception as e:
                    v2 = v2_report(float("nan"), int(traj_a0.shape[0]), expected_scenes=expected_scenes)
                    v2["reason"] = f"scorer error: {e}"
                    v2["traceback"] = traceback.format_exc()
                    write_json(small / "v2.json", v2)
                    write_json(small / "validity.json", {"V0": True, "V2": False, "gate": gate_before_training(True, False)})
                    return stop("stopped:V2", f"V2 scorer failed: {e}", 1)
                write_json(small / "v2.json", v2)
                status["phases_done"].append("V2")
                log(f"V2 pass={v2['pass']} pdms={v2['overall_pdms']} abs_diff={v2['abs_diff']}")
                flush()
                gate = gate_before_training(True, v2["pass"])
                write_json(small / "validity.json", {"V0": True, "V2": v2["pass"], "gate": gate})
                if not v2["pass"]:
                    pack_small(small, [p.name for p in small.iterdir() if p.is_file()], work / "small_outputs.tar.gz")
                    return stop("stopped:V2", f"V2 failed: {v2['reason']}", 1)
            if stop_after == "V2":
                pack_small(small, [p.name for p in small.iterdir() if p.is_file()], work / "small_outputs.tar.gz")
                flush(final="gates_passed")
                return 0

        else:
            log("train session: skipping V2; scoring sessions will run V2 and official PDM")

        # ----- Train A1–A5 (not A6, not A0), or load checkpoints in a scoring session -----
        train_data = load_shards(str(train_dir / "train_*.npz"))
        val_data = load_shards(str(train_dir / "val_*.npz"))
        log(f"train scenes={len(train_data['status'])} val scenes={len(val_data['status'])}")

        # Adapter parameter count from an untrained A2, used to pick A1 LoRA rank.
        probe, probe_params = build_model(core, TrainConfig(arm="A2", seed=0, device=device))
        probe.to(device)
        adapter_params = int(sum(p.numel() for p in probe_params))
        del probe

        histories = {}
        models = {"A0": a0_model}
        cfgs = {"A0": {0: cfg0}}
        ckpt_rows = []
        ckpt_out = Path(args.checkpoint_out) if getattr(args, "checkpoint_out", None) else (work / "checkpoints")
        resume = bool(getattr(args, "resume_checkpoints", False)) and session_mode != "score"
        resume_dirs = [ckpt_out]
        if getattr(args, "checkpoint_dir", None):
            try:
                resume_dirs.append(find_checkpoint_dir(Path(args.checkpoint_dir)))
            except FileNotFoundError:
                resume_dirs.append(Path(args.checkpoint_dir))
        resume_dirs.append(small)
        # Unique, existing first, preserving order.
        seen_dirs = set()
        dirs_unique = []
        for d in resume_dirs:
            if d is None:
                continue
            d = Path(d)
            key = d.resolve() if d.exists() else d
            if key in seen_dirs:
                continue
            seen_dirs.add(key)
            dirs_unique.append(d)
        resume_dirs = dirs_unique
        prior_rows = collect_manifest_rows(resume_dirs) if resume else []
        prior_manifest = {"runs": prior_rows}
        expected_shas = {}
        if getattr(args, "expected_ckpt_sha", None):
            expected_shas = load_expected_ckpt_shas(Path(args.expected_ckpt_sha))
            log(f"expected-ckpt-sha {args.expected_ckpt_sha}: {len(expected_shas)} pinned arm × seed runs")
        status["lr_selection"] = {}
        status["resumed_runs"] = []
        status["trained_runs"] = []
        status["remaining_runs"] = [format_run_key(a, s) for a, s in remaining_train_runs([], SEEDS, TRAIN_ARMS)]

        def _flush_train_manifest():
            ordered = merge_manifest_rows(prior_rows, ckpt_rows, SEEDS, TRAIN_ARMS)
            extra = {"adapter_params": adapter_params, "released_ckpt_sha256": ckpt_hash}
            write_manifest(ckpt_out / "checkpoints_manifest.json", ordered, extra=extra)
            write_manifest(small / "checkpoints_manifest.json", ordered, extra=extra)
            done = [(r["arm"], int(r["seed"])) for r in ordered]
            status["remaining_runs"] = [format_run_key(a, s) for a, s in remaining_train_runs(done, SEEDS, TRAIN_ARMS)]
            return ordered

        def _stop_train_session(arm, seed, when="before"):
            ordered = _flush_train_manifest()
            done = [(r["arm"], int(r["seed"])) for r in ordered]
            remaining = remaining_train_runs(done, SEEDS, TRAIN_ARMS)
            # Include the seed we have not started (or not finished) even if a stale file exists.
            if (arm, int(seed)) not in remaining:
                remaining = [(arm, int(seed))] + [r for r in remaining if r != (arm, int(seed))]
            status["remaining_runs"] = [format_run_key(a, s) for a, s in remaining]
            pack_small(small, [p.name for p in small.iterdir() if p.is_file()], work / "small_outputs.tar.gz")
            return stop("stopped:session", train_session_stop_message(arm, seed, remaining, when=when), 1)

        def _persist_lr(arm, lr_rep, *, method, src=None):
            doc = {
                "best_lr": lr_rep["best_lr"],
                "best_gate_lr_mult": float(lr_rep.get("best_gate_lr_mult", 1.0)),
                "val_l1_by_lr": {str(k): v for k, v in (lr_rep.get("val_l1_by_lr") or {}).items()},
                "val_l1_by_hparams": lr_rep.get("val_l1_by_hparams"),
                "method": method,
            }
            write_json(small / f"lr_{arm}.json", doc)
            write_json(ckpt_out / f"lr_{arm}.json", doc)
            rec = {"method": method}
            if src:
                rec["path"] = str(src)
            status["lr_selection"][arm] = rec
            return doc

        if session_mode != "score":
            if resume:
                log(f"resume-checkpoints enabled; searching {', '.join(str(d) for d in resume_dirs)}")
            for arm in TRAIN_ARMS:
                histories[arm] = {}
                cfgs[arm] = {}
                models[arm] = {}
                to_resume = {}
                to_train = []
                if resume:
                    for seed in SEEDS[arm]:
                        found_path = None
                        for d in resume_dirs:
                            cand = Path(d) / checkpoint_name(arm, seed)
                            if cand.is_file():
                                found_path = cand
                                break
                        rec, reason = accept_existing_checkpoint(
                            found_path if found_path is not None else (ckpt_out / checkpoint_name(arm, seed)),
                            arm, seed, manifest=prior_manifest, expected_shas=expected_shas or None,
                        )
                        if rec is not None:
                            dest = ckpt_out / checkpoint_name(arm, seed)
                            if found_path is not None and found_path.resolve() != dest.resolve():
                                dest.parent.mkdir(parents=True, exist_ok=True)
                                tmp = dest.with_name(dest.name + ".tmp")
                                shutil.copy2(found_path, tmp)
                                os.replace(tmp, dest)
                                rec, reason = accept_existing_checkpoint(
                                    dest, arm, seed, manifest={"runs": [rec]},
                                    expected_shas=expected_shas or None,
                                )
                            rec["path"] = dest.name
                            to_resume[int(seed)] = (rec, reason)
                        else:
                            if reason == "sha256_mismatch":
                                got = sha256_file(found_path) if found_path is not None and found_path.is_file() else None
                                log(f"retrain {arm} seed={seed}: sha256={got} != expected or manifest pin")
                            elif reason == "incomplete":
                                log(f"retrain {arm} seed={seed}: checkpoint present but incomplete or unreadable")
                            elif reason == "no_manifest_entry":
                                log(f"retrain {arm} seed={seed}: checkpoint present but no manifest entry and not loadable")
                            to_train.append(int(seed))
                else:
                    to_train = [int(s) for s in SEEDS[arm]]

                # Record valid resumes immediately so a later session-cap stop keeps them.
                for seed, (rec, reason) in to_resume.items():
                    ckpt_rows.append(rec)
                    status["resumed_runs"].append(format_run_key(arm, seed))
                    log(f"resumed {arm} seed={seed} sha256={rec['sha256']} via={reason}")
                if to_resume:
                    _flush_train_manifest()
                    pack_small(small, [p.name for p in small.iterdir() if p.is_file()], work / "small_outputs.tar.gz")
                    flush()

                if not to_train:
                    reused = load_recorded_lr(resume_dirs + [ckpt_out, small], arm) if resume else None
                    if reused is not None:
                        _persist_lr(arm, reused, method="reused", src=reused.get("_path"))
                        log(f"lr {arm} reused from {reused.get('_path')} best_lr={reused['best_lr']}")
                    else:
                        status["lr_selection"][arm] = {"method": "not_needed_resumed"}
                    status["phases_done"].append(f"train_{arm}")
                    flush()
                    continue

                first_seed = to_train[0]
                if time.time() - t_start > args.session_seconds - args.reserve_seconds:
                    return _stop_train_session(arm, first_seed, when="before")

                reused = load_recorded_lr(resume_dirs + [ckpt_out, small], arm) if resume else None
                if reused is not None:
                    lr_rep = reused
                    _persist_lr(arm, lr_rep, method="reused", src=reused.get("_path"))
                    log(f"lr {arm} reused from {reused.get('_path')} best_lr={lr_rep['best_lr']}")
                else:
                    base = TrainConfig(arm=arm, seed=0, epochs=args.epochs, batch_size=args.batch_size,
                                       device=device, amp_bf16=is_cuda_device(device))
                    lr_rep = select_lr(core, train_data, val_data, base, lrs=LRS, adapter_params=adapter_params)
                    _persist_lr(arm, lr_rep, method="rerun")
                    log(f"lr {arm} rerun best_lr={lr_rep['best_lr']}")
                best_lr = lr_rep["best_lr"]
                best_g = float(lr_rep.get("best_gate_lr_mult", 1.0))

                for seed in to_train:
                    if time.time() - t_start > args.session_seconds - args.reserve_seconds:
                        return _stop_train_session(arm, seed, when="during")
                    cfg = TrainConfig(arm=arm, seed=seed, lr=best_lr, gate_lr_mult=best_g,
                                      epochs=args.epochs, batch_size=args.batch_size, device=device,
                                      amp_bf16=is_cuda_device(device))
                    mid = load_train_state(ckpt_out, arm, seed) if resume else None
                    if mid is not None:
                        log(f"resume mid-seed {arm} seed={seed} from epoch {int(mid.get('epoch') or 0)}")

                    def _after_epoch(state, _arm=arm, _seed=seed):
                        save_train_state(ckpt_out, _arm, _seed, state)

                    result = train(core, train_data, val_data, cfg, adapter_params=adapter_params,
                                   resume_state=mid, after_epoch=_after_epoch)
                    histories[arm][seed] = result["history"]
                    models[arm][seed] = result["model"]
                    cfgs[arm][seed] = cfg
                    rec = save_run_checkpoint(
                        ckpt_out, arm, seed, result["model"], cfg,
                        extra={"n_trainable": result["n_trainable"],
                               "best_epoch": result.get("best_epoch"),
                               "adapter_params": adapter_params},
                    )
                    clear_train_state(ckpt_out, arm, seed)
                    # Per-seed checkpoint + manifest flush: a session-cap or preemption stop must not lose finished seeds.
                    ckpt_rows.append(rec)
                    status["trained_runs"].append(format_run_key(arm, seed))
                    _flush_train_manifest()
                    log(f"trained {arm} seed={seed} best_epoch={result.get('best_epoch')} "
                        f"n_trainable={result['n_trainable']} ckpt={rec['path']} sha256={rec['sha256']}")
                    pack_small(small, [p.name for p in small.iterdir() if p.is_file()], work / "small_outputs.tar.gz")
                    flush()
                status["phases_done"].append(f"train_{arm}")
                flush()
            if session_mode == "train":
                ordered = _flush_train_manifest()
                log(f"train session complete; {len(ordered)} checkpoints under {ckpt_out}")
                flush(final="train_complete")
                pack_small(small, [p.name for p in small.iterdir() if p.is_file()], work / "small_outputs.tar.gz")
                return 0
        else:
            # Scoring session: load only the planned trained arms. S1 must not require
            # train_complete, A4/A5 checkpoints, or A4/A5 LR records.
            run_spec_early = getattr(args, "score_runs", None)
            if not run_spec_early:
                return stop("stopped:score_runs", "--score-runs (S1, S2, S2A4, all, or ARM:SEED list) is required for a scoring session", 1)
            try:
                planned_runs_early = parse_score_runs(run_spec_early, seeds=SEEDS, train_arms=TRAIN_ARMS)
            except ValueError as e:
                return stop("stopped:score_runs", str(e), 1)
            need_ckpts = [(a, s) for a, s in planned_runs_early if a != "A0"]
            already = {}
            for arm, seed in planned_runs_early:
                rec, ps = existing_run_score_ok(small, arm, seed, expected_scenes)
                if rec is not None:
                    already[(arm, int(seed))] = (rec, ps)
            remaining_ckpts = [(a, s) for a, s in need_ckpts if (a, int(s)) not in already]
            if remaining_ckpts:
                try:
                    ckpt_dir = find_checkpoint_dir(Path(args.checkpoint_dir) if args.checkpoint_dir else ckpt_out)
                except FileNotFoundError as e:
                    return stop("stopped:checkpoints_missing", str(e), 1)
                manifest = {}
                man_path = ckpt_dir / "checkpoints_manifest.json"
                if man_path.is_file():
                    manifest = json.loads(man_path.read_text())
                    write_json(small / "checkpoints_manifest.json", manifest)
                sha_by = {(r["arm"], int(r["seed"])): r.get("sha256") for r in manifest.get("runs", [])}
                ap = manifest.get("adapter_params", adapter_params)
                log(f"loading checkpoints from {ckpt_dir} for {len(remaining_ckpts)} remaining trained runs")
                needed_arms = sorted({a for a, _ in remaining_ckpts}, key=lambda a: list(TRAIN_ARMS).index(a) if a in TRAIN_ARMS else 99)
                for arm in needed_arms:
                    models.setdefault(arm, {})
                    cfgs.setdefault(arm, {})
                    for seed in [s for a, s in remaining_ckpts if a == arm]:
                        want_sha = None
                        if expected_shas and (arm, int(seed)) in expected_shas:
                            want_sha = expected_shas[(arm, int(seed))]
                        else:
                            want_sha = sha_by.get((arm, int(seed)))
                        try:
                            model, cfg, got = load_run_checkpoint(
                                ckpt_dir, arm, seed, core, device,
                                expected_sha256=want_sha, adapter_params=ap,
                            )
                        except (FileNotFoundError, ValueError) as e:
                            return stop("stopped:checkpoints_missing", str(e), 1)
                        models[arm][seed] = model
                        cfgs[arm][seed] = cfg
                        log(f"loaded {arm} seed={seed} sha256={got}")
            else:
                log("all planned score tables already present; no checkpoints loaded")

        # ----- Score listed arm x seed runs; flush each result before the session limit -----
        if labels is None:
            # Pre-registered kinematic labels (PREREG §6) from the cached ground-truth future poses.
            labels = label_scenes(navtest["gt"])
            if expected_scenes == V2_N_SCENES:
                counts_path = REPO / "out_meta" / "navtest_subset_counts.json"
                if counts_path.is_file():
                    want_counts = json.loads(counts_path.read_text())
                    got = {"TURN": int((labels == "TURN").sum()), "LCM": int((labels == "LCM").sum()),
                           "OTHER": int((labels == "OTHER").sum()), "primary_subset": int((labels != "OTHER").sum())}
                    mismatches = {k: (got[k], want_counts[k]) for k in got if got[k] != want_counts[k]}
                    if mismatches:
                        return stop("stopped:label_counts",
                                    f"relabelled navtest counts {got} do not match {counts_path.name}: {mismatches}", 1)
        # Write labels now so a later session-limit stop still has them for the CPU merge.
        write_label_outputs(small, label_analysis_from_features(navtest, train_data, labels))
        pack_small(small, [p.name for p in small.iterdir() if p.is_file()], work / "small_outputs.tar.gz")

        run_spec = getattr(args, "score_runs", None) or ("all" if session_mode != "score" else None)
        if session_mode == "score" and not run_spec:
            return stop("stopped:score_runs", "--score-runs (S1, S2, S2A4, all, or ARM:SEED list) is required for a scoring session", 1)
        try:
            planned_runs = parse_score_runs(run_spec, seeds=SEEDS, train_arms=TRAIN_ARMS)
        except ValueError as e:
            return stop("stopped:score_runs", str(e), 1)
        if scorer is None:
            return stop("stopped:scorer_missing", "no scorer available after training", 1)
        estimate = float(getattr(args, "score_seconds_estimate", SCORE_SECONDS_ESTIMATE) or SCORE_SECONDS_ESTIMATE)
        scores = {}
        metrics = {}
        scored_runs = []
        skipped_runs = []
        for arm, seed in planned_runs:
            rec, ps = existing_run_score_ok(small, arm, seed, expected_scenes)
            if rec is not None:
                scores.setdefault(arm, {})[int(seed)] = np.asarray(ps, dtype=np.float64)
                metrics.setdefault(arm, {})[str(int(seed))] = {
                    "overall_pdms": rec["overall_pdms"],
                    "n_scenes": expected_scenes,
                    "components": rec.get("components"),
                }
                scored_runs.append((arm, int(seed)))
                skipped_runs.append(format_run_key(arm, seed))
                log(f"resumed score {arm} seed={seed} n_scenes={expected_scenes}")
                continue
            elapsed = time.time() - t_start
            if should_stop_before_run(elapsed, args.session_seconds, args.reserve_seconds, estimate):
                return stop("stopped:session",
                            f"session budget exhausted while scoring {arm} seed {seed}; "
                            f"{len(scored_runs)} runs flushed", 1)
            if arm == "A0":
                if traj_a0 is None:
                    cfg0 = cfgs["A0"][0]
                    traj = predict(models["A0"], navtest, cfg0)
                else:
                    traj = traj_a0
                raw = dict(scorer(traj))
            else:
                if seed not in models.get(arm, {}):
                    return stop("stopped:checkpoints_missing",
                                f"no loaded checkpoint for {arm} seed {seed}", 1)
                traj = predict(models[arm][seed], navtest, cfgs[arm][seed])
                raw = dict(scorer(traj))
            try:
                rec = write_run_score(small, arm, seed, raw, expected_scenes)
            except ValueError as e:
                return stop("stopped:scorer_shape", str(e), 1)
            ps = np.asarray(raw["per_scene"], dtype=np.float64)
            scores.setdefault(arm, {})[int(seed)] = ps
            metrics.setdefault(arm, {})[str(int(seed))] = {
                "overall_pdms": rec["overall_pdms"],
                "n_scenes": expected_scenes,
                "components": rec.get("components"),
            }
            scored_runs.append((arm, int(seed)))
            status["phases_done"].append(f"score_{arm}_{seed}")
            flush()
            pack_small(small, [p.name for p in small.iterdir() if p.is_file()], work / "small_outputs.tar.gz")
            log(f"scored {arm} seed={seed} n_scenes={expected_scenes}")
        if skipped_runs:
            status["resumed_score_runs"] = skipped_runs
        have = set(scored_runs)
        need_all = set(prereg_runs(SEEDS, TRAIN_ARMS))
        if have != need_all:
            log(f"score session flushed {len(scored_runs)} of {len(planned_runs)} listed runs; "
                "decision waits for a merge of A0–A4 (A5 is optional)")
            flush(final="score_complete")
            pack_small(small, [p.name for p in small.iterdir() if p.is_file()], work / "small_outputs.tar.gz")
            return 0

        decision = decide(scores, np.asarray(labels), validity={"V0": True, "V2": True})
        analysis = attach_analysis(scores, np.asarray(labels), navtest, train_data, decision)
        decision = annotate_a5_status(analysis["decision"], scores)
        analysis["decision"] = decision
        write_label_outputs(small, analysis)
        write_json(small / "predicted_effects.json", decision["predicted_effects"])
        write_json(small / "bootstrap_G.json", decision["bootstrap_G"])
        write_json(small / "stratified.json", decision["stratified"])
        write_json(small / "metrics.json", {"metrics": metrics, "decision": decision,
                                            "v0": v0, "v2": v2})
        write_json(small / "decision.json", decision)
        # Compact per-scene means only would drop seed structure; store a small npz of PDMS tables.
        np.savez(small / "scores_pdms.npz",
                 **{f"{arm}_{seed}": np.asarray(scores[arm][seed], dtype=np.float32)
                    for arm in scores for seed in scores[arm]})
        status["phases_done"].append("decide")
        meta = {
            "git": {"ic041_repo": head, "asserted_head": want or None},
            "inputs": {
                "navtest_kernel_slug": navtest_slug,
                "train_kernel_slug": train_slug,
                "navtest_features": str(args.navtest_features),
                "train_features": str(args.train_features),
                "checkpoint_path": str(args.checkpoint_path),
            },
            "streamed_bytes": bill["streamed"],
            "prior_streamed_bytes": bill["prior"],
            "stream_limit_bytes": cap,
            "job2_v5_stream_bytes": JOB2_V5_STREAM_BYTES,
            "job3_planned_stream_bytes": JOB3_PLANNED_STREAM_BYTES,
            "study_remaining_bytes": STUDY_REMAINING_BYTES,
            "study_cap_bytes": STUDY_CAP_BYTES,
            "checkpoint_sha256": ckpt_hash,
            "metric_cache_sha256": METRIC_CACHE_SHA256,
            "maps_sha256": (small / "maps_sha256.txt").read_text().split()[0] if (small / "maps_sha256.txt").is_file() else None,
            "official_pdm_scorer": official,
            "drivejepa_dir": str(args.drivejepa_dir) if args.drivejepa_dir else None,
            "navsim_dir": str(args.navsim_dir) if args.navsim_dir else None,
            "arms": list(TRAIN_ARMS),
            "seeds": {a: list(SEEDS[a]) for a in SEEDS},
            "a6_run": False,
            "device": device,
            "decision": decision,
        }
        write_json(small / "run_meta.json", meta)
        flush(final="complete")
        pack_small(small, [p.name for p in small.iterdir() if p.is_file()], work / "small_outputs.tar.gz")
        log(f"complete verdict={decision.get('verdict')} streamed={bill['streamed']} prior={bill['prior']}")
        return 0
    except Exception as e:
        tb = traceback.format_exc()
        try:
            log(tb)
        except Exception:
            pass
        return stop("stopped:error",
                    f"{type(e).__name__}: {e}", 1)


def main(argv=None) -> int:
    args = parse_args(argv)
    cap = resolve_stream_limit_bytes(getattr(args, "stream_limit_gb", None),
                                     getattr(args, "stream_limit_bytes", None))
    return run(args, stream_hook=make_job3_stream_hook(cap))


if __name__ == "__main__":
    sys.exit(main())
