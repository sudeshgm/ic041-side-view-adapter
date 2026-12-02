"""Resumable Job 3 sessions: checkpoints, time-guarded scoring, CPU merge."""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

from ic041.job3_sessions import (
    SCORE_SECONDS_ESTIMATE, SCORE_SESSION_RUNS, collect_scores, find_asset_bundle,
    load_run_checkpoint, map_ordered, parse_score_runs, prereg_runs,
    save_run_checkpoint, should_stop_before_run, write_run_score,
)
from ic041.planner import PlannerCore
from ic041.train import TrainConfig, build_model
from tools.run_job3 import SEEDS, TRAIN_ARMS, parse_args, run

from tests.test_job3_pipeline import _args, _core, _write_shards

REPO = Path(__file__).resolve().parents[1]


def test_score_session_lists_partition_every_prereg_run():
    all_runs = prereg_runs(SEEDS, TRAIN_ARMS)
    assert all_runs[0] == ("A0", 0)
    assert len(all_runs) == 25
    s1, s2 = list(SCORE_SESSION_RUNS["S1"]), list(SCORE_SESSION_RUNS["S2"])
    assert len(s1) == 17 and len(s2) == 8
    assert s1 + s2 == all_runs
    assert parse_score_runs("S1") == s1
    assert parse_score_runs("S2") == s2
    assert parse_score_runs("all", seeds=SEEDS, train_arms=TRAIN_ARMS) == all_runs
    assert parse_score_runs("A4:0-4,A5:0-2") == s2
    assert parse_score_runs("A1:0,A1:1") == [("A1", 0), ("A1", 1)]


def test_time_guard_uses_estimate_plus_reserve():
    assert not should_stop_before_run(0, 32400, 300, SCORE_SECONDS_ESTIMATE)
    # 8.7 h elapsed, 9 h session, 300 s reserve, 1405 s estimate: 0.3 h left, not enough for another run.
    assert should_stop_before_run(8.7 * 3600, 9 * 3600, 300, 1405)
    assert not should_stop_before_run(100, 3600, 0, 100)
    assert should_stop_before_run(100, 200, 0, 120)


def test_map_ordered_workers_match_serial():
    items = list(range(20))

    def fn(x):
        return x * x + 3

    assert map_ordered(fn, items, n_workers=0) == [fn(x) for x in items]
    assert map_ordered(fn, items, n_workers=4) == [fn(x) for x in items]


def test_checkpoint_roundtrip_records_sha256(tmp_path):
    core = _core()
    cfg = TrainConfig(arm="A2", seed=1, lr=1e-3, epochs=1, device="cpu", amp_bf16=False)
    model, params = build_model(core, cfg, adapter_params=664064)
    rec = save_run_checkpoint(tmp_path / "ckpts", "A2", 1, model, cfg,
                              extra={"n_trainable": int(sum(p.numel() for p in params)),
                                     "best_epoch": 3, "adapter_params": 664064})
    assert rec["sha256"]
    assert rec["path"] == "A2_seed1.pt"
    loaded, cfg2, got = load_run_checkpoint(
        tmp_path / "ckpts", "A2", 1, core, "cpu", expected_sha256=rec["sha256"],
        adapter_params=664064,
    )
    assert got == rec["sha256"]
    assert cfg2.arm == "A2" and cfg2.seed == 1
    for (k1, a), (k2, b) in zip(model.state_dict().items(), loaded.state_dict().items()):
        assert k1 == k2 and torch.equal(a.cpu(), b.cpu())
    with pytest.raises(ValueError, match="SHA-256"):
        load_run_checkpoint(tmp_path / "ckpts", "A2", 1, core, "cpu",
                            expected_sha256="0" * 64, adapter_params=664064)


def test_write_and_collect_run_scores_then_merge(tmp_path):
    n = 8
    rng = np.random.default_rng(0)
    runs = prereg_runs(SEEDS, TRAIN_ARMS)
    d1, d2 = tmp_path / "s1" / "small", tmp_path / "s2" / "small"
    d1.mkdir(parents=True)
    d2.mkdir(parents=True)
    mid = 17  # S1 length
    for i, (arm, seed) in enumerate(runs):
        dest = d1 if i < mid else d2
        ps = rng.random(n) * 100
        write_run_score(dest, arm, seed, {"per_scene": ps, "components": {"NC": 1.0}}, n)
    scores, metrics, found = collect_scores([tmp_path / "s1", tmp_path / "s2"], runs)
    assert found == runs
    assert scores["A0"][0].shape == (n,)
    assert "4" in metrics["A1"] and "2" in metrics["A5"]
    with pytest.raises(FileNotFoundError, match="missing scores"):
        collect_scores([tmp_path / "s1"], runs)


def _tiny_args(tmp: Path, n=16, **extra):
    args = _args(tmp, n=n, session_seconds=extra.pop("session_seconds", 3600),
                 skip_stream=extra.pop("skip_stream", True))
    # Rebuild with extra flags.
    argv = [
        "--work", str(tmp / "work"),
        "--scratch", str(tmp / "scratch"),
        "--navtest-features", str(tmp / "nav"),
        "--train-features", str(tmp / "train"),
        "--checkpoint-path", str(tmp / "dummy.ckpt"),
        "--session-seconds", str(extra.get("session_seconds_flag", 3600) if False else args.session_seconds),
        "--reserve-seconds", str(extra.get("reserve_seconds", 0)),
        "--allow-cpu",
        "--ic041-dir", str(REPO),
        "--skip-stream",
        "--skip-env-gate",
        "--skip-smoke",
        "--epochs", "1",
        "--session", extra.get("session", "all"),
    ]
    if extra.get("score_runs"):
        argv.extend(["--score-runs", extra["score_runs"]])
    if extra.get("checkpoint_dir"):
        argv.extend(["--checkpoint-dir", extra["checkpoint_dir"]])
    if extra.get("checkpoint_out"):
        argv.extend(["--checkpoint-out", extra["checkpoint_out"]])
    if extra.get("assets_dir"):
        argv.extend(["--assets-dir", extra["assets_dir"]])
    if extra.get("score_inputs"):
        argv.extend(["--score-inputs", extra["score_inputs"]])
    if extra.get("score_seconds_estimate") is not None:
        argv.extend(["--score-seconds-estimate", str(extra["score_seconds_estimate"])])
    if extra.get("session_seconds") is not None:
        # replace the earlier session-seconds value
        for i, a in enumerate(argv):
            if a == "--session-seconds":
                argv[i + 1] = str(extra["session_seconds"])
    if extra.get("skip_stream") is False:
        argv.remove("--skip-stream")
    return parse_args(argv)


def _const_scorer(n, value=80.0):
    def scorer(traj):
        ps = np.full(int(traj.shape[0]), float(value), dtype=np.float64)
        return {"overall_pdms": float(value), "n_scenes": int(traj.shape[0]),
                "components": {"NC": 1.0}, "per_scene": ps}
    return scorer


def test_train_session_writes_checkpoints_and_not_decision(tmp_path):
    args = _tiny_args(tmp_path, n=16, session="train")
    rc = run(args, core=_core(), check_ckpt=False, expected_scenes=16, n_v0=8,
             scorer=_const_scorer(16))
    assert rc == 0
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "train_complete"
    assert "train_A5" in status["phases_done"]
    assert "V2" not in status["phases_done"]
    assert not (tmp_path / "work" / "small" / "decision.json").is_file()
    man = json.loads((tmp_path / "work" / "checkpoints" / "checkpoints_manifest.json").read_text())
    assert len(man["runs"]) == 24
    shas = {r["sha256"] for r in man["runs"]}
    assert len(shas) >= 1
    assert (tmp_path / "work" / "checkpoints" / "A1_seed0.pt").is_file()
    assert (tmp_path / "work" / "checkpoints" / "A5_seed2.pt").is_file()


def test_score_session_time_guard_flushes_partial_runs(tmp_path):
    # Train first (1 epoch, synthetic scorer unused).
    args_t = _tiny_args(tmp_path, n=16, session="train")
    assert run(args_t, core=_core(), check_ckpt=False, expected_scenes=16, n_v0=8,
               scorer=_const_scorer(16)) == 0
    ckpt_dir = str(tmp_path / "work" / "checkpoints")
    # New work dir for the scoring session; huge estimate so only the first run fits.
    score_tmp = tmp_path / "score"
    score_tmp.mkdir()
    # Reuse the same shards by pointing at the existing nav/train dirs via a second parse.
    args = _tiny_args(tmp_path, n=16, session="score", score_runs="S2",
                      checkpoint_dir=ckpt_dir, session_seconds=5,
                      reserve_seconds=0, score_seconds_estimate=10)
    # overwrite work to a fresh folder so we do not clobber train outputs
    raw = vars(args).copy()
    # parse_args namespace: rebuild with a different --work
    argv_work = tmp_path / "score_work"
    args = _tiny_args(tmp_path, n=16, session="score", score_runs="A4:0,A4:1",
                      checkpoint_dir=ckpt_dir, session_seconds=1_000_000,
                      reserve_seconds=0, score_seconds_estimate=0)
    # Point work at a clean directory by constructing args again more carefully.
    from tools.run_job3 import parse_args
    args = parse_args([
        "--work", str(tmp_path / "score_work"),
        "--scratch", str(tmp_path / "scratch"),
        "--navtest-features", str(tmp_path / "nav"),
        "--train-features", str(tmp_path / "train"),
        "--checkpoint-path", str(tmp_path / "dummy.ckpt"),
        "--checkpoint-dir", ckpt_dir,
        "--session", "score",
        "--score-runs", "A4:0,A4:1",
        "--session-seconds", "2",
        "--reserve-seconds", "0",
        "--score-seconds-estimate", "10",
        "--allow-cpu",
        "--ic041-dir", str(REPO),
        "--skip-stream",
        "--skip-env-gate",
        "--skip-smoke",
        "--epochs", "1",
    ])

    # First run starts because elapsed ~0 < 10; after it, the guard stops before A4:1.
    # But V2+predict may already exceed 2 seconds. Use a large session and a fake clock instead.
    args.session_seconds = 100
    args.score_seconds_estimate = 50
    args.reserve_seconds = 0
    times = iter([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # startup / V0 / V2
                  0.5, 0.5,  # first guard
                  60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0])  # after first run

    # Simpler: huge estimate so even the first run is refused after tiny elapsed? That would flush 0.
    # Use real time with long session and estimate 0 so both fit; that's not a guard test.
    # Monkeypatch time.time.
    import tools.run_job3 as rj
    clock = {"t": 0.0}

    def fake_time():
        return clock["t"]

    monkey_times = []

    # Advance the clock past the estimate only after the first score file appears.
    orig = rj.time.time

    def wrapped():
        t = orig()
        small = tmp_path / "score_work" / "small"
        if (small / "scores_A4_seed0.npz").is_file():
            return 10_000.0
        return 0.0

    rj.time.time = wrapped
    try:
        rc = run(args, core=_core(), check_ckpt=False, expected_scenes=16, n_v0=8,
                 scorer=_const_scorer(16, 89.0), stop_after=None)
    finally:
        rj.time.time = orig
    assert rc == 1
    status = json.loads((tmp_path / "score_work" / "small" / "status.json").read_text())
    assert status["final"] == "stopped:session"
    assert (tmp_path / "score_work" / "small" / "scores_A4_seed0.npz").is_file()
    assert not (tmp_path / "score_work" / "small" / "scores_A4_seed1.npz").is_file()
    assert not (tmp_path / "score_work" / "small" / "decision.json").is_file()
    # Packed tarball contains the flushed run.
    tar = tmp_path / "score_work" / "small_outputs.tar.gz"
    assert tar.is_file()
    with tarfile.open(tar, "r:gz") as tf:
        names = tf.getnames()
    assert "scores_A4_seed0.npz" in names
    assert "scores_A4_seed1.npz" not in names


def test_score_session_completes_subset_without_decision(tmp_path):
    args_t = _tiny_args(tmp_path, n=16, session="train")
    assert run(args_t, core=_core(), check_ckpt=False, expected_scenes=16, n_v0=8,
               scorer=_const_scorer(16)) == 0
    args = parse_args([
        "--work", str(tmp_path / "score_work"),
        "--scratch", str(tmp_path / "scratch"),
        "--navtest-features", str(tmp_path / "nav"),
        "--train-features", str(tmp_path / "train"),
        "--checkpoint-path", str(tmp_path / "dummy.ckpt"),
        "--checkpoint-dir", str(tmp_path / "work" / "checkpoints"),
        "--session", "score",
        "--score-runs", "A3:0,A3:1",
        "--session-seconds", "3600",
        "--reserve-seconds", "0",
        "--score-seconds-estimate", "1",
        "--allow-cpu",
        "--ic041-dir", str(REPO),
        "--skip-stream",
        "--skip-env-gate",
        "--skip-smoke",
        "--epochs", "1",
    ])
    rc = run(args, core=_core(), check_ckpt=False, expected_scenes=16, n_v0=8,
             scorer=_const_scorer(16, 89.0))
    assert rc == 0
    status = json.loads((tmp_path / "score_work" / "small" / "status.json").read_text())
    assert status["final"] == "score_complete"
    assert (tmp_path / "score_work" / "small" / "scores_A3_seed0.json").is_file()
    assert (tmp_path / "score_work" / "small" / "scores_A3_seed1.json").is_file()
    assert not (tmp_path / "score_work" / "small" / "decision.json").is_file()
    # Labels were flushed for the later merge.
    assert (tmp_path / "score_work" / "small" / "navtest_stratum_labels.csv").is_file()


def test_merge_builds_decision_from_flushed_shards(tmp_path):
    n = 16
    labels = ["TURN"] * 8 + ["OTHER"] * 8
    # Build complete synthetic scores + labels without training.
    s1, s2 = tmp_path / "m1" / "small", tmp_path / "m2" / "small"
    s1.mkdir(parents=True)
    s2.mkdir(parents=True)
    rng = np.random.default_rng(1)
    for i, (arm, seed) in enumerate(prereg_runs(SEEDS, TRAIN_ARMS)):
        dest = s1 if i < 17 else s2
        # A2 slightly above others so the rule can return a defined verdict.
        base = 90.0 if arm == "A2" else 80.0
        write_run_score(dest, arm, seed, {"per_scene": np.full(n, base), "components": {"NC": 1.0}}, n)
    # Labels in s1
    import csv
    with open(s1 / "navtest_stratum_labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["token", "label", "map_location", "dist_m", "stratum"])
        w.writeheader()
        for i, lab in enumerate(labels):
            w.writerow({"token": f"t{i}", "label": lab, "map_location": "sg-one-north",
                        "dist_m": 5.0 if i < 8 else 50.0, "stratum": "near" if i < 8 else "far"})
    (s1 / "validity.json").write_text(json.dumps({"V0": True, "V2": True}) + "\n")
    (s1 / "v2.json").write_text(json.dumps({"pass": True, "overall_pdms": 89.0, "n_scenes": n}) + "\n")
    args = parse_args([
        "--work", str(tmp_path / "merge_work"),
        "--session", "merge",
        "--score-inputs", f"{tmp_path / 'm1'},{tmp_path / 'm2'}",
        "--allow-cpu",
        "--ic041-dir", str(REPO),
        "--skip-stream",
        "--skip-env-gate",
        "--skip-smoke",
        "--session-seconds", "3600",
        "--reserve-seconds", "0",
    ])
    rc = run(args, check_ckpt=False)
    assert rc == 0
    decision = json.loads((tmp_path / "merge_work" / "small" / "decision.json").read_text())
    assert "verdict" in decision
    assert (tmp_path / "merge_work" / "small" / "metrics.json").is_file()
    status = json.loads((tmp_path / "merge_work" / "small" / "status.json").read_text())
    assert status["final"] == "complete"


def test_score_session_refuses_to_stream_without_attached_assets(tmp_path):
    _tiny_args(tmp_path, n=16, session="train")  # just to create shards/ckpt dummy
    args = parse_args([
        "--work", str(tmp_path / "score_work"),
        "--scratch", str(tmp_path / "scratch"),
        "--navtest-features", str(tmp_path / "nav"),
        "--train-features", str(tmp_path / "train"),
        "--checkpoint-path", str(tmp_path / "dummy.ckpt"),
        "--session", "score",
        "--score-runs", "A0:0",
        "--allow-cpu",
        "--ic041-dir", str(REPO),
        "--skip-env-gate",
        "--skip-smoke",
        "--session-seconds", "3600",
        "--reserve-seconds", "0",
        # no --skip-stream, no --assets-dir, no --allow-stream
    ])
    rc = run(args, core=_core(), check_ckpt=False, expected_scenes=16, n_v0=8,
             scorer=_const_scorer(16))
    assert rc == 1
    status = json.loads((tmp_path / "score_work" / "small" / "status.json").read_text())
    assert status["final"] == "stopped:assets_missing"
    assert status["streamed_bytes"] == 0


def _tiny_scoring_archives(tmp: Path):
    """Minimal metric-cache tar and maps zip that persist_scoring_assets can extract."""
    import tarfile
    import zipfile

    src = tmp / "asset_src"
    cache = src / "metric_cache"
    (cache / "metadata").mkdir(parents=True)
    (cache / "metadata" / "metadata.csv").write_text("token\n")
    tar = tmp / "metric_cache.tar"
    with tarfile.open(tar, "w") as tf:
        tf.add(cache, arcname="metric_cache")
    maps = tmp / "maps_src" / "maps"
    maps.mkdir(parents=True)
    (maps / "dummy.gpkg").write_bytes(b"map")
    zpath = tmp / "nuplan-maps-v1.1.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(maps / "dummy.gpkg", "maps/dummy.gpkg")
    return tar, zpath


def _copy_stream_hook(tar: Path, zpath: Path, billed_cache=3_182_510_080, billed_maps=970_997_691):
    import shutil

    def hook(url, dest, size, sha, already_streamed=0, reserved_after=0):
        dest = Path(dest)
        if dest.name.endswith(".tar"):
            shutil.copy2(tar, dest)
            return billed_cache
        shutil.copy2(zpath, dest)
        return billed_maps

    return hook


def _v6_like_asset_bundle(tmp: Path, streamed_bytes=0, manifest_bytes=(3_182_510_080, 970_997_691)):
    """Kernel-output layout like Job 3 v6 session C: status 0, manifest has the real sizes."""
    import hashlib

    root = tmp / "ic041-job3-cache" / "job3"
    assets = root / "scoring_assets"
    small = root / "small"
    assets.mkdir(parents=True)
    small.mkdir(parents=True)
    tar, zpath = _tiny_scoring_archives(tmp / "src")
    import shutil
    shutil.copy2(tar, assets / "metric_cache.tar")
    shutil.copy2(zpath, assets / "nuplan-maps-v1.1.zip")
    man = {
        "metric_cache.tar": {
            "path": "metric_cache.tar",
            "sha256": hashlib.sha256((assets / "metric_cache.tar").read_bytes()).hexdigest(),
            "bytes": manifest_bytes[0],
        },
        "nuplan-maps-v1.1.zip": {
            "path": "nuplan-maps-v1.1.zip",
            "sha256": hashlib.sha256((assets / "nuplan-maps-v1.1.zip").read_bytes()).hexdigest(),
            "bytes": manifest_bytes[1],
        },
        "cache_root": "metric_cache_extract/metric_cache",
        "maps_root": "maps_extract/maps",
    }
    (assets / "ASSETS_MANIFEST.json").write_text(json.dumps(man) + "\n")
    (small / "assets_manifest.json").write_text(json.dumps(man) + "\n")
    (small / "status.json").write_text(json.dumps({
        "final": "cache_complete",
        "phases_done": ["env", "scoring_assets"],
        "streamed_bytes": streamed_bytes,
    }) + "\n")
    return root, assets


def test_cache_session_does_not_need_a_gpu(tmp_path):
    import hashlib
    import subprocess
    import tools.run_job3 as rj

    tar, zpath = _tiny_scoring_archives(tmp_path)
    maps_sha = hashlib.sha256(zpath.read_bytes()).hexdigest()
    cache_sha = hashlib.sha256(tar.read_bytes()).hexdigest()
    head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    args = parse_args([
        "--work", str(tmp_path / "work"),
        "--scratch", str(tmp_path / "scratch"),
        "--assets-out", str(tmp_path / "work" / "scoring_assets"),
        "--session", "cache",
        "--session-seconds", "3600",
        "--reserve-seconds", "0",
        "--ic041-dir", str(REPO),
        "--skip-env-gate",
        "--skip-smoke",
        "--maps-sha256", maps_sha,
        "--assert-head", head,
        # no --allow-cpu: cache session must still run on CPU
    ])
    orig = rj.METRIC_CACHE_SHA256
    rj.METRIC_CACHE_SHA256 = cache_sha
    try:
        rc = run(args, stream_hook=_copy_stream_hook(tar, zpath), check_ckpt=False)
    finally:
        rj.METRIC_CACHE_SHA256 = orig
    assert rc == 0
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "cache_complete"
    assert status["final"] != "stopped:no_gpu"
    assert status["streamed_bytes"] == 4_153_507_771


def test_env_gate_requires_drivejepa_and_navsim_dirs(tmp_path):
    args = parse_args([
        "--work", str(tmp_path / "work"),
        "--scratch", str(tmp_path / "scratch"),
        "--session", "cache",
        "--allow-cpu",
        "--ic041-dir", str(REPO),
        "--skip-smoke",
        "--session-seconds", "3600",
        "--reserve-seconds", "0",
        # no --skip-env-gate, no --drivejepa-dir, no --navsim-dir
    ])
    rc = run(args, check_ckpt=False)
    assert rc == 1
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "stopped:env"
    assert status["streamed_bytes"] == 0
    env = json.loads((tmp_path / "work" / "small" / "env_gate.json").read_text())
    assert env["pass"] is False
    reason = env.get("reason") or ""
    assert "--drivejepa-dir" in reason and "--navsim-dir" in reason

    # Merge does not reach the env gate and does not require those dirs.
    # (A missing score list is a merge-input stop, not stopped:env.)
    args_m = parse_args([
        "--work", str(tmp_path / "merge_work"),
        "--session", "merge",
        "--allow-cpu",
        "--ic041-dir", str(REPO),
        "--skip-env-gate",
        "--skip-smoke",
        "--session-seconds", "60",
        "--reserve-seconds", "0",
    ])
    # Even without skip-env-gate, merge returns before the gate. Test that path:
    args_m.skip_env_gate = False
    rc = run(args_m, check_ckpt=False)
    assert rc == 1
    status = json.loads((tmp_path / "merge_work" / "small" / "status.json").read_text())
    assert status["final"] != "stopped:env"
    assert status["final"].startswith("stopped:merge_")


def test_cache_session_records_streamed_bytes_and_later_sessions_count_prior(tmp_path):
    import hashlib
    from tools.run_job3 import JOB3_STREAM_LIMIT_BYTES, _stream_scoring_assets, stream_allows
    from ic041.job3_sessions import prior_billed_bytes

    # Unit: v6 layout (status 0) falls back to the manifest sizes.
    root, assets = _v6_like_asset_bundle(tmp_path / "c0", streamed_bytes=0)
    bundle = find_asset_bundle(root)
    assert prior_billed_bytes(root, bundle) == 4_153_507_771
    assert prior_billed_bytes(assets, bundle) == 4_153_507_771
    # A positive status (retries) wins over the manifest.
    root2, assets2 = _v6_like_asset_bundle(tmp_path / "c1", streamed_bytes=5_000_000_000)
    assert prior_billed_bytes(root2, find_asset_bundle(root2)) == 5_000_000_000

    # Cache session flush must record this session's billed total, not 0.
    import tools.run_job3 as rj
    tar, zpath = _tiny_scoring_archives(tmp_path / "fresh")
    maps_sha = hashlib.sha256(zpath.read_bytes()).hexdigest()
    cache_sha = hashlib.sha256(tar.read_bytes()).hexdigest()
    args = parse_args([
        "--work", str(tmp_path / "cache_work"),
        "--scratch", str(tmp_path / "scratch"),
        "--assets-out", str(tmp_path / "cache_work" / "scoring_assets"),
        "--session", "cache",
        "--allow-cpu",
        "--ic041-dir", str(REPO),
        "--skip-env-gate",
        "--skip-smoke",
        "--maps-sha256", maps_sha,
        "--session-seconds", "3600",
        "--reserve-seconds", "0",
    ])
    orig = rj.METRIC_CACHE_SHA256
    rj.METRIC_CACHE_SHA256 = cache_sha
    try:
        rc = run(args, stream_hook=_copy_stream_hook(tar, zpath), check_ckpt=False)
    finally:
        rj.METRIC_CACHE_SHA256 = orig
    assert rc == 0
    status = json.loads((tmp_path / "cache_work" / "small" / "status.json").read_text())
    assert status["final"] == "cache_complete"
    assert status["streamed_bytes"] == 4_153_507_771
    assert status["prior_streamed_bytes"] == 0

    # Cap checks in a later session add the attached C bill. Re-streaming the
    # same assets would exceed 6,410,358,417 B.
    assert not stream_allows(4_153_507_771, 4_153_507_771, JOB3_STREAM_LIMIT_BYTES)
    bill = {"streamed": 0, "prior": 4_153_507_771}
    seen = []

    def hook(url, dest, size, sha, already_streamed=0, reserved_after=0):
        seen.append(already_streamed)
        raise AssertionError("must not start a re-stream when the cache session already billed the cap")

    stopped = {}

    def stop(final, msg, rc):
        stopped["final"] = final
        stopped["msg"] = msg
        return rc

    def log(_msg):
        return None

    def flush(final=None, stop=None):
        return None

    streamed, paths, err = _stream_scoring_assets(
        args, scratch=tmp_path / "scratch2", cap=JOB3_STREAM_LIMIT_BYTES, bill=bill,
        stream_hook=hook, small=tmp_path / "cache_work" / "small",
        stop=stop, log=log, flush=flush, status={},
    )
    assert err == 1
    assert stopped["final"] == "stopped:stream_limit"
    assert seen == []
    assert bill["streamed"] == 0

    # A score session that attaches the v6-like bundle records prior_streamed_bytes
    # and does not add them to this session's streamed_bytes.
    _tiny_args(tmp_path, n=16, session="train")
    maps_sha = __import__("hashlib").sha256((assets / "nuplan-maps-v1.1.zip").read_bytes()).hexdigest()
    args_s = parse_args([
        "--work", str(tmp_path / "score_work"),
        "--scratch", str(tmp_path / "scratch"),
        "--navtest-features", str(tmp_path / "nav"),
        "--train-features", str(tmp_path / "train"),
        "--checkpoint-path", str(tmp_path / "dummy.ckpt"),
        "--session", "score",
        "--score-runs", "A0:0",
        "--assets-dir", str(root),
        "--maps-sha256", maps_sha,
        "--allow-cpu",
        "--ic041-dir", str(REPO),
        "--skip-stream",
        "--skip-env-gate",
        "--skip-smoke",
        "--session-seconds", "3600",
        "--reserve-seconds", "0",
    ])
    rc = run(args_s, core=_core(), check_ckpt=False, expected_scenes=16, n_v0=8,
             scorer=_const_scorer(16, 89.0))
    status = json.loads((tmp_path / "score_work" / "small" / "status.json").read_text())
    assert status["prior_streamed_bytes"] == 4_153_507_771
    assert status["streamed_bytes"] == 0
