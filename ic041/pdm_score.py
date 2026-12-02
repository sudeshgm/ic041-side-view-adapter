"""Official NAVSIM v1 PDM scoring, wired as Drive-JEPA's navtest eval does it.

Drive-JEPA commit 548bb82 evaluates the perception-free agent with
``navsim_v1/scripts/evaluation/eval_drive_jepa_perception_free.sh``, which
puts ``navsim_v1`` first on ``PYTHONPATH`` and calls
``navsim.planning.script.run_pdm_score`` → ``navsim.evaluate.pdm_score.pdm_score``.
That is the path used here. The standalone NAVSIM pin (0a380a90) remains the
study's devkit pin; it is not the first import for v1 PDMS.

Predicted poses are mapped to ``navsim.common.dataclasses.Trajectory`` with
``TrajectorySampling(time_horizon=4, interval_length=0.5)`` (8 poses), matching
the released planner and the Trajectory default. The simulator and scorer use
the official proposal sampling (40 poses, 0.1 s) and ``PDMScorerConfig``
defaults, which equal ``default_scoring_parameters.yaml``.

Metric-cache loading follows ``MetricCacheLoader``: read the metadata CSV,
look up each token, ``lzma``+pickle load. After extract, CSV paths are rewritten
to the local cache root (as the Drive-JEPA README requires).

Raw PDM ``score`` is in [0, 1]; this module reports PDMS on the pre-registered
0–100 scale (× 100). A missing or invalid token is a failure, not a skipped
subset. A stand-in scorer is not provided here; tests inject one.
"""
from __future__ import annotations

import csv
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Model trajectory: released planner / Trajectory default.
TRAJECTORY_NUM_POSES = 8
TRAJECTORY_TIME_HORIZON = 4.0
TRAJECTORY_INTERVAL = 0.5
# Official hydra proposal_sampling in default_scoring_parameters.yaml.
PROPOSAL_NUM_POSES = 40
PROPOSAL_INTERVAL = 0.1
PDMS_SCALE = 100.0  # raw score [0, 1] → PREREG 0–100
PREFLIGHT_N = 8
NUPLAN_MAP_VERSION = "nuplan-maps-v1.0"
DRIVEJEPA_COMMIT = "548bb8215e3aae18e162a0f12f1ba83b4d3eb57e"
NAVSIM_COMMIT = "0a380a9063d7162ec93d0f51e9990ebac585f720"

# PDMResults field → pre-registered component name (PREREG.md §6).
COMPONENT_FIELDS = {
    "NC": "no_at_fault_collisions",
    "DAC": "drivable_area_compliance",
    "EP": "ego_progress",
    "TTC": "time_to_collision_within_bound",
    "C": "comfort",
}


class PDMScoreError(RuntimeError):
    """Raised when official scoring cannot run honestly (import, paths, missing tokens)."""


@dataclass
class TrajectoryView:
    """Minimal Trajectory-compatible object used when navsim is not imported."""

    poses: np.ndarray
    trajectory_sampling: Any


@dataclass
class SamplingView:
    time_horizon: float
    interval_length: float
    num_poses: int


def model_sampling(cls=None):
    """TrajectorySampling for the 8-pose / 4 s / 0.5 s planner output."""
    return make_sampling(cls, TRAJECTORY_NUM_POSES, TRAJECTORY_INTERVAL, TRAJECTORY_TIME_HORIZON)


def proposal_sampling(cls=None):
    """TrajectorySampling for the official PDM simulator/scorer (40 × 0.1 s)."""
    return make_sampling(cls, PROPOSAL_NUM_POSES, PROPOSAL_INTERVAL, PROPOSAL_NUM_POSES * PROPOSAL_INTERVAL)


def make_sampling(cls, num_poses: int, interval_length: float, time_horizon: float):
    if cls is None:
        return SamplingView(time_horizon=float(time_horizon), interval_length=float(interval_length),
                            num_poses=int(num_poses))
    # nuplan's TrajectorySampling accepts subsets of these kwargs depending on version.
    for kwargs in (
        dict(time_horizon=time_horizon, interval_length=interval_length, num_poses=num_poses),
        dict(num_poses=num_poses, interval_length=interval_length),
        dict(time_horizon=time_horizon, interval_length=interval_length),
    ):
        try:
            obj = cls(**kwargs)
            if getattr(obj, "num_poses", num_poses) != num_poses:
                continue
            return obj
        except TypeError:
            continue
    raise PDMScoreError(f"could not construct TrajectorySampling with {cls}")


def poses_to_navsim_trajectory(poses, trajectory_cls=None, sampling_cls=None):
    """Map an (8, 3) ego-frame pose array (x, y, heading) to a navsim Trajectory.

    ``trajectory_cls`` / ``sampling_cls`` default to the official navsim / nuplan
    classes when importable, otherwise to :class:`TrajectoryView`.
    """
    arr = np.asarray(poses, dtype=np.float32)
    if arr.ndim != 2 or arr.shape != (TRAJECTORY_NUM_POSES, 3):
        raise PDMScoreError(
            f"trajectory poses must have shape ({TRAJECTORY_NUM_POSES}, 3) for "
            f"{TRAJECTORY_TIME_HORIZON}s at {TRAJECTORY_INTERVAL}s; got {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise PDMScoreError("trajectory poses contain a non-finite value")
    sampling = model_sampling(sampling_cls)
    if trajectory_cls is None:
        return TrajectoryView(poses=arr, trajectory_sampling=sampling)
    return trajectory_cls(poses=arr, trajectory_sampling=sampling)


def drivejepa_navsim_root(drivejepa_dir: Path) -> Path:
    """Return the navsim_v1 tree that eval_drive_jepa_perception_free.sh puts on PYTHONPATH."""
    d = Path(drivejepa_dir)
    candidates = [d / "navsim_v1", d]
    for c in candidates:
        if (c / "navsim" / "evaluate" / "pdm_score.py").is_file() and (
            c / "navsim" / "planning" / "script" / "run_pdm_score.py"
        ).is_file():
            return c
    raise PDMScoreError(
        f"Drive-JEPA navsim_v1 (eval_drive_jepa_perception_free.sh) was not found under {d}"
    )



# Official nuplan-devkit pin used by Drive-JEPA 548bb82 and navsim 0a380a9.
# Tag nuplan-devkit-v1.2 resolves to this commit.
NUPLAN_DEVKIT_GIT = "https://github.com/motional/nuplan-devkit"
NUPLAN_DEVKIT_TAG = "nuplan-devkit-v1.2"
NUPLAN_DEVKIT_COMMIT = "ce3c323af01c0d7ec5672f7832ef53f9c679aab0"


def prepare_official_imports(drivejepa_dir: Path, maps_root: Optional[Path] = None) -> Path:
    """Put Drive-JEPA navsim_v1 first on sys.path and set the map env vars the eval uses."""
    root = drivejepa_navsim_root(drivejepa_dir)
    inserted = str(root)
    if inserted in sys.path:
        sys.path.remove(inserted)
    sys.path.insert(0, inserted)
    os.environ["NAVSIM_DEVKIT_ROOT"] = inserted
    os.environ["NUPLAN_MAP_VERSION"] = NUPLAN_MAP_VERSION
    if maps_root is not None:
        os.environ["NUPLAN_MAPS_ROOT"] = str(Path(maps_root))
    return root


def import_official_pdm(drivejepa_dir: Path, maps_root: Optional[Path] = None) -> Dict[str, Any]:
    """Import the official scorer symbols from Drive-JEPA navsim_v1. Fails with a clear reason."""
    prepare_official_imports(drivejepa_dir, maps_root=maps_root)
    try:
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
        from navsim.common.dataclasses import Trajectory
        from navsim.common.dataloader import MetricCacheLoader
        from navsim.evaluate.pdm_score import pdm_score
        from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
        from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    except Exception as e:
        raise PDMScoreError(
            f"failed to import official PDM scorer from Drive-JEPA navsim_v1 ({drivejepa_dir}): {e}"
        ) from e
    return {
        "TrajectorySampling": TrajectorySampling,
        "Trajectory": Trajectory,
        "MetricCacheLoader": MetricCacheLoader,
        "pdm_score": pdm_score,
        "PDMSimulator": PDMSimulator,
        "PDMScorer": PDMScorer,
        "PDMScorerConfig": PDMScorerConfig,
    }


def build_simulator_and_scorer(mods: Mapping[str, Any]) -> Tuple[Any, Any]:
    """Instantiate PDMSimulator and PDMScorer with the official yaml defaults."""
    sampling = proposal_sampling(mods["TrajectorySampling"])
    simulator = mods["PDMSimulator"](proposal_sampling=sampling)
    scorer = mods["PDMScorer"](proposal_sampling=sampling, config=mods["PDMScorerConfig"]())
    if simulator.proposal_sampling.num_poses != scorer.proposal_sampling.num_poses:
        raise PDMScoreError("simulator and scorer proposal sampling differ")
    return simulator, scorer



def env_gate_requirement_error(drivejepa_dir, navsim_dir) -> Optional[str]:
    """Return a clear error if the env gate is missing its required checkouts, else None.

    The official import chain lives under Drive-JEPA ``navsim_v1``. The navsim
    checkout is the pinned tree used with that scorer on the Job 3 host.
    """
    problems = []
    if not drivejepa_dir:
        problems.append(
            "--drivejepa-dir is required (Drive-JEPA "
            "548bb8215e3aae18e162a0f12f1ba83b4d3eb57e, navsim_v1 first on sys.path)"
        )
    elif not Path(drivejepa_dir).is_dir():
        problems.append(f"--drivejepa-dir is not a directory: {drivejepa_dir}")
    if not navsim_dir:
        problems.append("--navsim-dir is required (navsim 0a380a9063d7162ec93d0f51e9990ebac585f720)")
    elif not Path(navsim_dir).is_dir():
        problems.append(f"--navsim-dir is not a directory: {navsim_dir}")
    if not problems:
        return None
    return "env gate requires --drivejepa-dir and --navsim-dir; " + "; ".join(problems)


def run_env_gate(drivejepa_dir: Optional[Path]) -> Dict[str, Any]:
    """Import the official scorer chain and build a tiny synthetic Trajectory / simulator.

    Does not read metric-cache or map files. Any failure is a PDMScoreError.
    """
    if not drivejepa_dir:
        raise PDMScoreError(
            "env gate requires --drivejepa-dir pointing at Drive-JEPA "
            "548bb8215e3aae18e162a0f12f1ba83b4d3eb57e (navsim_v1 first on sys.path)"
        )
    drivejepa_dir = Path(drivejepa_dir)
    try:
        mods = import_official_pdm(drivejepa_dir, maps_root=None)
        # Explicit map-API symbols pulled transitively by pdm_score / dataclasses.
        from nuplan.common.maps.nuplan_map.map_factory import NuPlanMapFactory, get_maps_api
        from nuplan.database.maps_db.gpkg_mapsdb import GPKGMapsDB, MAP_LOCATIONS
        from nuplan.common.actor_state.state_representation import StateSE2
        if not callable(get_maps_api) or NuPlanMapFactory is None or GPKGMapsDB is None:
            raise PDMScoreError("nuplan map factory symbols are missing after import")
        if not MAP_LOCATIONS:
            raise PDMScoreError("MAP_LOCATIONS is empty")
        sampling = model_sampling(mods["TrajectorySampling"])
        poses = np.zeros((int(sampling.num_poses), 3), dtype=np.float32)
        traj = mods["Trajectory"](poses=poses, trajectory_sampling=sampling)
        if tuple(getattr(traj.poses, "shape", ())) != (int(sampling.num_poses), 3):
            raise PDMScoreError(f"synthetic Trajectory has unexpected shape {getattr(traj, 'poses', None)}")
        simulator, scorer = build_simulator_and_scorer(mods)
        StateSE2(0.0, 0.0, 0.0)
        if simulator is None or scorer is None:
            raise PDMScoreError("PDMSimulator or PDMScorer did not construct")
        return {
            "pass": True,
            "nuplan_devkit_commit": NUPLAN_DEVKIT_COMMIT,
            "synthetic": "Trajectory+PDMSimulator+PDMScorer+StateSE2",
            "n_poses": int(sampling.num_poses),
            "map_locations": sorted(MAP_LOCATIONS),
            "symbols": [
                "navsim.evaluate.pdm_score.pdm_score",
                "PDMSimulator", "PDMScorer", "MetricCacheLoader",
                "NuPlanMapFactory", "get_maps_api", "MAP_LOCATIONS",
            ],
        }
    except PDMScoreError:
        raise
    except Exception as e:
        raise PDMScoreError(
            f"official scorer env gate failed: {type(e).__name__}: {e}"
        ) from e




def index_metric_cache_files(cache_root: Path, file_name: str = "metric_cache.pkl") -> Dict[str, Path]:
    """Map token → cache file. The official layout is ``<log>/<scenario_type>/<token>/metric_cache.pkl``.

    Token is the parent directory of the pickle, matching Drive-JEPA navsim_v1
    ``MetricCacheLoader`` (``path.split("/")[-2]``). A token that appears more than
    once is an error.
    """
    cache_root = Path(cache_root)
    found: Dict[str, Path] = {}
    for p in cache_root.rglob(file_name):
        if not p.is_file():
            continue
        token = p.parent.name
        if token in found:
            raise PDMScoreError(
                f"duplicate metric cache token {token}: {found[token]} and {p}"
            )
        found[token] = p
    return found


def rewrite_metric_cache_metadata(cache_root: Path) -> Path:
    """Rewrite metadata CSV paths so they point at this extract (Drive-JEPA README step).

    Paths are resolved by token: find ``<token>/metric_cache.pkl`` at any depth under
    ``cache_root`` (the released cache uses ``<log>/unknown/<token>/metric_cache.pkl``,
    not ``cache_root/<token>/metric_cache.pkl``). The rewritten line is the local
    absolute path, which is what ``MetricCacheLoader._load_metric_cache_paths`` reads
    (token = ``path.split("/")[-2]``, then ``lzma.open`` of that path). Every CSV
    under ``metadata/`` is rewritten. Missing or duplicate tokens fail clearly.
    Returns the last CSV that was rewritten.
    """
    cache_root = Path(cache_root)
    metadata_dir = cache_root / "metadata"
    if not metadata_dir.is_dir():
        raise PDMScoreError(f"metric cache has no metadata/ directory under {cache_root}")
    csvs = sorted(p for p in metadata_dir.iterdir() if p.suffix == ".csv")
    if not csvs:
        raise PDMScoreError(f"no metadata CSV in {metadata_dir}")
    index = index_metric_cache_files(cache_root)
    last = csvs[0]
    for csv_path in csvs:
        lines = csv_path.read_text().splitlines()
        if not lines:
            raise PDMScoreError(f"empty metric-cache metadata CSV {csv_path}")
        header, rows = lines[0], lines[1:]
        out_rows = []
        for raw in rows:
            raw = raw.strip()
            if not raw:
                continue
            # Loader treats each non-header line as a single path
            # (``f.read().splitlines()[1:]`` then ``path.split("/")[-2]``).
            parts = next(csv.reader([raw]))
            original = parts[0]
            token = Path(original).parent.name
            local = index.get(token)
            if local is None or not local.is_file():
                raise PDMScoreError(
                    f"metric cache file for token {token} is missing under {cache_root} "
                    f"(CSV had {original})"
                )
            # Forward slashes so MetricCacheLoader's split("/")[-2] is the token.
            out_rows.append(local.as_posix())
        csv_path.write_text(header + "\n" + "\n".join(out_rows) + ("\n" if out_rows else ""))
        last = csv_path
    return last


def resolve_maps_root(extract_dir: Path) -> Path:
    """Match Drive-JEPA ``download_maps.sh``: unzip yields nuplan-maps-v1.0, renamed to maps."""
    extract_dir = Path(extract_dir)
    maps = extract_dir / "maps"
    src = extract_dir / "nuplan-maps-v1.0"
    if src.is_dir() and not maps.exists():
        src.rename(maps)
    if maps.is_dir():
        return maps
    if src.is_dir():
        return src
    raise PDMScoreError(
        f"nuPlan maps extract was not found as {maps} or {src} under {extract_dir}"
    )


def pinned_maps_sha256(manifest_text: Optional[str]) -> Optional[str]:
    """Return a 64-hex SHA-256 for nuplan-maps-v1.1.zip if the manifest lists one.

    A size-only note such as 'recorded at download' is not a pin.
    """
    if not manifest_text:
        return None
    # Prefer a table row or a labelled field that names the maps zip and a hash.
    hex64 = re.compile(r"\b([0-9a-fA-F]{64})\b")
    for line in manifest_text.splitlines():
        if "nuplan-maps-v1.1" not in line and "nuplan-maps-v1.1.zip" not in line:
            continue
        if "recorded at download" in line.lower() and not hex64.search(line):
            return None
        m = hex64.search(line)
        if m:
            return m.group(1).lower()
    return None


def load_maps_pin_from_repo(repo: Optional[Path] = None) -> Optional[str]:
    if repo is None:
        repo = Path(__file__).resolve().parents[1]
    checksums = Path(repo) / "CHECKSUMS.md"
    if checksums.is_file():
        return pinned_maps_sha256(checksums.read_text())
    return None


def _rows_by_token(rows: Sequence[Mapping]) -> Dict[str, Mapping]:
    out = {}
    for r in rows:
        tok = str(r["token"])
        if tok in out:
            raise PDMScoreError(f"duplicate PDM row for token {tok}")
        out[tok] = r
    return out


def aggregate_pdm_rows(rows: Sequence[Mapping], tokens: Sequence[str], *,
                       expected_scenes: Optional[int] = None,
                       scale: float = PDMS_SCALE) -> Dict:
    """Align official per-scene rows to ``tokens`` and build the scorer return dict.

    Every token must be present and ``valid``. PDMS is ``scale * score`` (default 100).
    """
    tokens = [str(t) for t in tokens]
    if expected_scenes is not None and len(tokens) != int(expected_scenes):
        raise PDMScoreError(f"token list length {len(tokens)} != expected {expected_scenes}")
    by = _rows_by_token(rows)
    missing = [t for t in tokens if t not in by]
    if missing:
        raise PDMScoreError(f"{len(missing)} navtest tokens have no PDM row (first: {missing[:5]})")
    invalid = [t for t in tokens if not bool(by[t].get("valid", False))]
    if invalid:
        raise PDMScoreError(f"{len(invalid)} scenes failed official PDM scoring (first: {invalid[:5]})")
    per = []
    comps = {k: [] for k in COMPONENT_FIELDS}
    for t in tokens:
        r = by[t]
        if "score" not in r or r["score"] is None or not np.isfinite(r["score"]):
            raise PDMScoreError(f"non-finite or missing PDM score for token {t}")
        per.append(float(r["score"]) * scale)
        for short, field in COMPONENT_FIELDS.items():
            if field not in r:
                raise PDMScoreError(f"PDM row for {t} is missing component {field}")
            comps[short].append(float(r[field]))
    per_arr = np.asarray(per, dtype=np.float64)
    component_means = {k: float(np.mean(v)) for k, v in comps.items()}
    return {
        "overall_pdms": float(per_arr.mean()),
        "n_scenes": int(len(tokens)),
        "per_scene": per_arr,
        "components": component_means,
        "scale": float(scale),
        "tokens": tokens,
    }


def _pdm_row_from_result(token: str, result) -> Dict:
    row = {"token": token, "valid": True}
    for short, field in COMPONENT_FIELDS.items():
        row[field] = float(getattr(result, field))
    row["score"] = float(result.score)
    row["driving_direction_compliance"] = float(getattr(result, "driving_direction_compliance", 0.0))
    return row


def open_official_scorer_session(
    *,
    cache_root: Path,
    maps_root: Path,
    drivejepa_dir: Path,
) -> Dict[str, Any]:
    """Import official PDM once, rewrite metadata, and load the metric cache.

    The returned session is reused for every arm × seed in a scoring session so the
    cache is not re-indexed per run. This does not change the PDMS of any scene.
    """
    mods = import_official_pdm(drivejepa_dir, maps_root=maps_root)
    rewrite_metric_cache_metadata(Path(cache_root))
    loader = mods["MetricCacheLoader"](Path(cache_root))
    simulator, scorer = build_simulator_and_scorer(mods)
    return {
        "mods": mods,
        "loader": loader,
        "simulator": simulator,
        "scorer": scorer,
        "cache_root": Path(cache_root),
        "maps_root": Path(maps_root),
        "drivejepa_dir": Path(drivejepa_dir),
    }


def _score_token_with_session(session: Mapping[str, Any], token: str, poses_row: np.ndarray) -> Dict:
    mods = session["mods"]
    loader = session["loader"]
    simulator = session["simulator"]
    scorer = session["scorer"]
    metric_cache = loader.get_from_token(token)
    traj = poses_to_navsim_trajectory(
        poses_row, trajectory_cls=mods["Trajectory"], sampling_cls=mods["TrajectorySampling"]
    )
    result = mods["pdm_score"](
        metric_cache=metric_cache,
        model_trajectory=traj,
        future_sampling=simulator.proposal_sampling,
        simulator=simulator,
        scorer=scorer,
    )
    return _pdm_row_from_result(token, result)


def score_trajectories_official(
    poses: np.ndarray,
    tokens: Sequence[str],
    *,
    cache_root: Path,
    maps_root: Path,
    drivejepa_dir: Path,
    expected_scenes: Optional[int] = None,
    token_subset: Optional[Sequence[str]] = None,
    session: Optional[Mapping[str, Any]] = None,
    n_workers: int = 0,
) -> Dict:
    """Score ego-frame pose arrays with the official pdm_score + metric cache.

    ``poses`` is (N, 8, 3), rows aligned with ``tokens``. ``token_subset`` scores
    only those tokens (preflight); the result still refuses missing/invalid rows
    inside the subset. Full V2 must pass ``expected_scenes`` equal to all of navtest.
    ``session`` reuses a cache/simulator opened by :func:`open_official_scorer_session`.
    ``n_workers`` > 1 maps tokens with a thread pool; rows are gathered in token
    order so the aggregate PDMS is unchanged. Each worker thread gets its own
    simulator and scorer; the metric-cache loader is shared.
    """
    tokens = [str(t) for t in tokens]
    poses = np.asarray(poses, dtype=np.float32)
    if poses.ndim != 3 or poses.shape[1:] != (TRAJECTORY_NUM_POSES, 3) or poses.shape[0] != len(tokens):
        raise PDMScoreError(
            f"poses must be (N, {TRAJECTORY_NUM_POSES}, 3) aligned with tokens; "
            f"got {poses.shape} vs N={len(tokens)}"
        )
    want = [str(t) for t in (token_subset if token_subset is not None else tokens)]
    index = {t: i for i, t in enumerate(tokens)}
    missing = [t for t in want if t not in index]
    if missing:
        raise PDMScoreError(f"requested tokens are not in the trajectory table: {missing[:5]}")
    if session is None:
        session = open_official_scorer_session(
            cache_root=cache_root, maps_root=maps_root, drivejepa_dir=drivejepa_dir,
        )
    loader = session["loader"]
    mods = session["mods"]
    cache_tokens = set(loader.tokens)
    not_in_cache = [t for t in want if t not in cache_tokens]
    if not_in_cache:
        raise PDMScoreError(
            f"{len(not_in_cache)} tokens are missing from the metric cache "
            f"(first: {not_in_cache[:5]}); V2 cannot skip them"
        )

    # Thread-local simulator/scorer so parallel workers do not share mutable PDM state.
    import threading
    tls = threading.local()

    def _one(token: str) -> Dict:
        if int(n_workers or 0) > 1:
            loc = getattr(tls, "pair", None)
            if loc is None:
                loc = build_simulator_and_scorer(mods)
                tls.pair = loc
            sim, scr = loc
            local = {**dict(session), "simulator": sim, "scorer": scr}
            return _score_token_with_session(local, token, poses[index[token]])
        return _score_token_with_session(session, token, poses[index[token]])

    from .job3_sessions import map_ordered
    rows = map_ordered(_one, want, n_workers=int(n_workers or 0))
    exp = expected_scenes if token_subset is None else len(want)
    return aggregate_pdm_rows(rows, want, expected_scenes=exp)


def make_official_scorer(
    tokens: Sequence[str],
    *,
    cache_root: Path,
    maps_root: Path,
    drivejepa_dir: Path,
    expected_scenes: int,
    n_workers: int = 0,
    session: Optional[Mapping[str, Any]] = None,
) -> Callable[[np.ndarray], Dict]:
    """Return ``scorer(traj) -> dict`` for ``run_v2`` / Job 3, bound to these tokens and paths.

    The official metric cache, simulator and scorer are opened once and reused
    for every subsequent call (every arm × seed in the session).
    """
    tokens = [str(t) for t in tokens]
    state = {"session": session}

    def scorer(traj: np.ndarray) -> Dict:
        if state["session"] is None:
            # Open once, on the first call, so tests can monkeypatch
            # score_trajectories_official without importing the official stack.
            try:
                state["session"] = open_official_scorer_session(
                    cache_root=cache_root, maps_root=maps_root, drivejepa_dir=drivejepa_dir,
                )
            except PDMScoreError:
                # Leave session None; score_trajectories_official may itself be
                # a test stand-in that does not need the official imports.
                state["session"] = None
        return score_trajectories_official(
            traj, tokens,
            cache_root=cache_root, maps_root=maps_root, drivejepa_dir=drivejepa_dir,
            expected_scenes=expected_scenes, session=state["session"], n_workers=n_workers,
        )

    return scorer


def preflight_official_scorer(
    poses: np.ndarray,
    tokens: Sequence[str],
    *,
    cache_root: Path,
    maps_root: Path,
    drivejepa_dir: Path,
    n: int = PREFLIGHT_N,
) -> Dict:
    """Import the official scorer and score ``n`` scenes; raise PDMScoreError on failure."""
    tokens = [str(t) for t in tokens]
    if len(tokens) < n:
        raise PDMScoreError(f"preflight needs {n} scenes, got {len(tokens)}")
    # Deterministic handful: first n in SHA-256(token + "ic041") order (same salt as V0).
    from .validity import token_sort_key
    order = sorted(range(len(tokens)), key=lambda i: token_sort_key(tokens[i]))
    subset = [tokens[i] for i in order[:n]]
    import_official_pdm(drivejepa_dir, maps_root=maps_root)  # fail fast on import
    return score_trajectories_official(
        poses, tokens,
        cache_root=cache_root, maps_root=maps_root, drivejepa_dir=drivejepa_dir,
        token_subset=subset, expected_scenes=n,
    )
