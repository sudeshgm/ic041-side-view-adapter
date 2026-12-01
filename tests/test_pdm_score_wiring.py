"""CPU tests for official PDM trajectory conversion and Job 3 scorer wiring.

navsim / nuplan are not required; official imports are mocked. No real metric
cache or maps are used. The stand-in remains test-only.
"""
import json
import types
from pathlib import Path

import numpy as np
import pytest

from ic041.pdm_score import (
    COMPONENT_FIELDS, PDMS_SCALE, PREFLIGHT_N, TRAJECTORY_INTERVAL,
    TRAJECTORY_NUM_POSES, TRAJECTORY_TIME_HORIZON, PDMScoreError,
    TrajectoryView, aggregate_pdm_rows, drivejepa_navsim_root,
    make_official_scorer, model_sampling, pinned_maps_sha256, poses_to_navsim_trajectory,
    proposal_sampling, resolve_maps_root, index_metric_cache_files, rewrite_metric_cache_metadata,
)


def test_poses_to_navsim_trajectory_uses_official_8x3_sampling():
    poses = np.zeros((8, 3), dtype=np.float32)
    poses[:, 0] = np.arange(8)
    traj = poses_to_navsim_trajectory(poses)
    assert isinstance(traj, TrajectoryView)
    assert traj.poses.shape == (TRAJECTORY_NUM_POSES, 3) == (8, 3)
    assert traj.trajectory_sampling.num_poses == 8
    assert traj.trajectory_sampling.time_horizon == TRAJECTORY_TIME_HORIZON == 4.0
    assert traj.trajectory_sampling.interval_length == TRAJECTORY_INTERVAL == 0.5
    np.testing.assert_array_equal(traj.poses[:, 0], np.arange(8, dtype=np.float32))


def test_poses_to_navsim_trajectory_rejects_wrong_length_or_nan():
    with pytest.raises(PDMScoreError, match="\\(8, 3\\)"):
        poses_to_navsim_trajectory(np.zeros((7, 3)))
    with pytest.raises(PDMScoreError, match="\\(8, 3\\)"):
        poses_to_navsim_trajectory(np.zeros((8, 2)))
    bad = np.zeros((8, 3), dtype=np.float32)
    bad[3, 1] = np.nan
    with pytest.raises(PDMScoreError, match="non-finite"):
        poses_to_navsim_trajectory(bad)


def test_poses_to_navsim_trajectory_uses_injected_official_classes():
    calls = {}

    class FakeSampling:
        def __init__(self, time_horizon=4, interval_length=0.5, num_poses=8):
            self.time_horizon = time_horizon
            self.interval_length = interval_length
            self.num_poses = num_poses
            calls["sampling"] = True

    class FakeTrajectory:
        def __init__(self, poses, trajectory_sampling):
            assert poses.shape == (trajectory_sampling.num_poses, 3)
            self.poses = poses
            self.trajectory_sampling = trajectory_sampling
            calls["traj"] = True

    poses = np.ones((8, 3), dtype=np.float32)
    traj = poses_to_navsim_trajectory(poses, trajectory_cls=FakeTrajectory, sampling_cls=FakeSampling)
    assert calls["sampling"] and calls["traj"]
    assert isinstance(traj, FakeTrajectory)
    assert traj.trajectory_sampling.num_poses == 8


def test_proposal_sampling_matches_official_yaml():
    s = proposal_sampling()
    assert s.num_poses == 40
    assert s.interval_length == 0.1
    assert s.time_horizon == pytest.approx(4.0)
    m = model_sampling()
    assert m.num_poses == 8 and m.interval_length == 0.5 and m.time_horizon == 4.0


def test_rewrite_metric_cache_metadata_remaps_csv_paths(tmp_path):
    cache = tmp_path / "metric_cache"
    for tok in ("aaa", "bbb"):
        (cache / tok).mkdir(parents=True)
        (cache / tok / "metric_cache.pkl").write_bytes(b"x")
    meta = cache / "metadata"
    meta.mkdir()
    csv = meta / "metadata.csv"
    csv.write_text(
        "file_name\n"
        "/old/host/metric_cache/aaa/metric_cache.pkl\n"
        "/old/host/metric_cache/bbb/metric_cache.pkl\n"
    )
    rewrite_metric_cache_metadata(cache)
    lines = csv.read_text().splitlines()
    assert lines[0] == "file_name"
    assert lines[1] == str(cache / "aaa" / "metric_cache.pkl")
    assert lines[2] == str(cache / "bbb" / "metric_cache.pkl")
    assert (cache / "aaa" / "metric_cache.pkl").is_file()




def test_rewrite_metric_cache_metadata_nested_log_unknown_token_layout(tmp_path):
    """Released cache layout: <log>/unknown/<token>/metric_cache.pkl, as in Job 3 v1."""
    cache = tmp_path / "metric_cache"
    log_name = "2021.09.29.19.02.14_veh-28_03198_03360"
    tok = "7da6ba784b8b5ff0"
    tok2 = "aaaaaaaaaaaaaaaa"
    for token in (tok, tok2):
        d = cache / log_name / "unknown" / token
        d.mkdir(parents=True)
        (d / "metric_cache.pkl").write_bytes(b"x")
    meta = cache / "metadata"
    meta.mkdir()
    csv = meta / "metadata.csv"
    csv.write_text(
        "file_name\n"
        f"/home/linhan/projects/navsim_workspace/exp/metric_cache/{log_name}/unknown/{tok}/metric_cache.pkl\n"
        f"/home/linhan/projects/navsim_workspace/exp/metric_cache/{log_name}/unknown/{tok2}/metric_cache.pkl\n"
    )
    rewrite_metric_cache_metadata(cache)
    lines = csv.read_text().splitlines()
    assert lines[0] == "file_name"
    local1 = cache / log_name / "unknown" / tok / "metric_cache.pkl"
    local2 = cache / log_name / "unknown" / tok2 / "metric_cache.pkl"
    assert lines[1] == local1.as_posix()
    assert lines[2] == local2.as_posix()
    # Drive-JEPA MetricCacheLoader: token is path.split("/")[-2], then open that path.
    parsed = {p.split("/")[-2]: p for p in lines[1:]}
    assert parsed[tok] == local1.as_posix()
    assert parsed[tok2] == local2.as_posix()
    assert Path(parsed[tok]).is_file()


def test_rewrite_metric_cache_metadata_fails_on_duplicate_token(tmp_path):
    cache = tmp_path / "metric_cache"
    for log in ("log-a", "log-b"):
        d = cache / log / "unknown" / "dupetoken"
        d.mkdir(parents=True)
        (d / "metric_cache.pkl").write_bytes(b"x")
    meta = cache / "metadata"
    meta.mkdir()
    (meta / "metadata.csv").write_text(
        "file_name\n/old/metric_cache/log-a/unknown/dupetoken/metric_cache.pkl\n"
    )
    import pytest
    from ic041.pdm_score import PDMScoreError
    with pytest.raises(PDMScoreError, match="duplicate metric cache token dupetoken"):
        rewrite_metric_cache_metadata(cache)

def test_rewrite_metric_cache_metadata_fails_if_a_file_is_missing(tmp_path):
    cache = tmp_path / "metric_cache"
    (cache / "aaa").mkdir(parents=True)
    (cache / "aaa" / "metric_cache.pkl").write_bytes(b"x")
    meta = cache / "metadata"
    meta.mkdir()
    (meta / "metadata.csv").write_text("file_name\n/old/metric_cache/aaa/metric_cache.pkl\n/old/metric_cache/zzz/metric_cache.pkl\n")
    with pytest.raises(PDMScoreError, match="zzz"):
        rewrite_metric_cache_metadata(cache)


def test_resolve_maps_root_renames_nuplan_maps_v1_0(tmp_path):
    src = tmp_path / "nuplan-maps-v1.0"
    src.mkdir()
    (src / "placeholder").write_text("ok")
    root = resolve_maps_root(tmp_path)
    assert root == tmp_path / "maps"
    assert root.is_dir()
    assert not src.exists()
    assert (root / "placeholder").is_file()


def test_pinned_maps_sha256_reads_a_hash_only_when_listed():
    assert pinned_maps_sha256("") is None
    assert pinned_maps_sha256("nuPlan maps v1.1 `nuplan-maps-v1.1.zip` | 970,997,691 | recorded at download") is None
    h = "ab" * 32
    text = f"| `nuplan-maps-v1.1.zip` | 970,997,691 | `{h}` |"
    assert pinned_maps_sha256(text) == h
    # CHECKSUMS.md pins the hash recorded from the Job 3 v1 download.
    checksums = Path(__file__).resolve().parents[1] / "CHECKSUMS.md"
    assert pinned_maps_sha256(checksums.read_text()) == "444860429f9a3bcf89a6459d683fa82eb9219aa259d8d9b8cdefdb37f0b56b05"


def _row(token, score, valid=True, **comp):
    base = {field: 1.0 for field in COMPONENT_FIELDS.values()}
    base.update(comp)
    base.update({"token": token, "score": score, "valid": valid})
    return base


def test_aggregate_pdm_rows_scales_to_0_100_and_refuses_gaps():
    tokens = ["t0", "t1"]
    rows = [_row("t0", 0.89), _row("t1", 0.91, ego_progress=0.5)]
    out = aggregate_pdm_rows(rows, tokens, expected_scenes=2)
    assert out["n_scenes"] == 2
    assert out["scale"] == PDMS_SCALE == 100.0
    assert out["overall_pdms"] == pytest.approx(90.0)
    np.testing.assert_allclose(out["per_scene"], [89.0, 91.0])
    assert out["components"]["EP"] == pytest.approx(0.75)
    with pytest.raises(PDMScoreError, match="no PDM row"):
        aggregate_pdm_rows(rows, ["t0", "t1", "t2"], expected_scenes=3)
    with pytest.raises(PDMScoreError, match="failed official"):
        aggregate_pdm_rows([_row("t0", 0.9, valid=False), _row("t1", 0.9)], tokens)
    with pytest.raises(PDMScoreError, match="expected"):
        aggregate_pdm_rows(rows, tokens, expected_scenes=12_146)


def test_drivejepa_navsim_root_requires_the_v1_eval_scripts(tmp_path):
    with pytest.raises(PDMScoreError, match="navsim_v1"):
        drivejepa_navsim_root(tmp_path)
    v1 = tmp_path / "navsim_v1"
    ev = v1 / "navsim" / "evaluate"
    sc = v1 / "navsim" / "planning" / "script"
    ev.mkdir(parents=True)
    sc.mkdir(parents=True)
    (ev / "pdm_score.py").write_text("#")
    (sc / "run_pdm_score.py").write_text("#")
    assert drivejepa_navsim_root(tmp_path) == v1
    # A bare navsim_v1 checkout is also accepted.
    assert drivejepa_navsim_root(v1) == v1


def test_make_official_scorer_uses_injected_backend_via_monkeypatch(tmp_path, monkeypatch):
    import ic041.pdm_score as M

    tokens = ["a", "b"]
    poses = np.zeros((2, 8, 3), dtype=np.float32)
    seen = {}

    def fake_score(p, toks, **kwargs):
        seen["tokens"] = list(toks)
        seen["expected"] = kwargs["expected_scenes"]
        seen["cache"] = Path(kwargs["cache_root"])
        seen["maps"] = Path(kwargs["maps_root"])
        assert p.shape == (2, 8, 3)
        return {"overall_pdms": 89.0, "n_scenes": 2, "per_scene": np.array([88.0, 90.0]),
                "components": {"NC": 1.0, "DAC": 1.0, "EP": 0.8, "TTC": 1.0, "C": 1.0}}

    monkeypatch.setattr(M, "score_trajectories_official", fake_score)
    scorer = make_official_scorer(
        tokens, cache_root=tmp_path / "cache", maps_root=tmp_path / "maps",
        drivejepa_dir=tmp_path / "dj", expected_scenes=2,
    )
    out = scorer(poses)
    assert out["overall_pdms"] == 89.0 and out["n_scenes"] == 2
    assert seen["tokens"] == tokens and seen["expected"] == 2
    assert seen["cache"] == tmp_path / "cache"


def test_official_path_is_used_and_stand_in_is_not_imported_from_pdm_score():
    import ic041.pdm_score as M
    assert not hasattr(M, "default_scorer_unavailable")
    assert not hasattr(M, "stand_in")
    # The production builder has no fallback score; import failure is PDMScoreError.
    with pytest.raises(PDMScoreError):
        M.import_official_pdm(Path("/no/such/drive-jepa"))
