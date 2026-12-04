"""Resumable Job 3 sessions: checkpoints, time-guarded scoring, CPU merge."""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

from ic041.job3_sessions import (
    SCORE_SECONDS_ESTIMATE, SCORE_SESSION_RUNS, accept_existing_checkpoint,
    atomic_torch_save, atomic_write_text, checkpoint_is_complete, collect_scores,
    decision_runs, existing_run_score_ok, find_asset_bundle, load_expected_ckpt_shas,
    load_run_checkpoint, load_train_state, map_ordered, matching_resume_record,
    merge_manifest_rows, parse_score_runs, prereg_runs, remaining_train_runs,
    save_run_checkpoint, save_train_state, should_stop_before_run,
    train_session_stop_message, write_run_score,
)
from ic041.planner import PlannerCore
from ic041.train import TrainConfig, build_model, train as train_arm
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
    s2a4 = list(SCORE_SESSION_RUNS["S2A4"])
    assert s2a4 == s2[:5] and len(s2a4) == 5
    assert parse_score_runs("S2A4") == s2a4
    assert parse_score_runs("all", seeds=SEEDS, train_arms=TRAIN_ARMS) == all_runs
    assert parse_score_runs("A4:0-4,A5:0-2") == s2
    assert parse_score_runs("A1:0,A1:1") == [("A1", 0), ("A1", 1)]
    assert decision_runs(SEEDS) == [r for r in all_runs if r[0] != "A5"]
    assert len(decision_runs(SEEDS)) == 22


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
    if extra.get("resume_checkpoints"):
        argv.append("--resume-checkpoints")
    if extra.get("no_resume_checkpoints"):
        argv.append("--no-resume-checkpoints")
    if extra.get("expected_ckpt_sha"):
        argv.extend(["--expected-ckpt-sha", extra["expected_ckpt_sha"]])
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


def test_matching_resume_skips_on_sha_match_and_retrains_otherwise(tmp_path):
    ckpt = tmp_path / "A1_seed0.pt"
    ckpt.write_bytes(b"ckpt-a1-s0")
    from ic041.job3_sessions import sha256_file
    sha = sha256_file(ckpt)
    man = {"runs": [{"arm": "A1", "seed": 0, "path": "A1_seed0.pt", "sha256": sha, "bytes": 10}]}
    rec, reason = matching_resume_record(ckpt, "A1", 0, man)
    assert reason == "match" and rec["sha256"] == sha

    rec, reason = matching_resume_record(tmp_path / "missing.pt", "A1", 0, man)
    assert rec is None and reason == "missing"

    rec, reason = matching_resume_record(ckpt, "A1", 0, {"runs": []})
    assert rec is None and reason == "no_manifest_entry"

    man["runs"][0]["sha256"] = "0" * 64
    rec, reason = matching_resume_record(ckpt, "A1", 0, man)
    assert rec is None and reason == "sha256_mismatch"


def test_merge_manifest_keeps_old_entries_and_adds_new():
    old = [
        {"arm": "A1", "seed": 0, "sha256": "aa"},
        {"arm": "A1", "seed": 1, "sha256": "bb"},
    ]
    new = [
        {"arm": "A1", "seed": 1, "sha256": "BB-new"},  # retrained, replaces
        {"arm": "A5", "seed": 0, "sha256": "cc"},
    ]
    merged = merge_manifest_rows(old, new, SEEDS, TRAIN_ARMS)
    by = {(r["arm"], r["seed"]): r["sha256"] for r in merged}
    assert by[("A1", 0)] == "aa"
    assert by[("A1", 1)] == "BB-new"
    assert by[("A5", 0)] == "cc"
    arms_order = [(r["arm"], r["seed"]) for r in merged]
    assert arms_order == [("A1", 0), ("A1", 1), ("A5", 0)]


def test_train_stop_message_lists_remaining_runs():
    remaining = remaining_train_runs([("A1", 0)], {"A1": (0, 1), "A5": (0, 1, 2)}, ("A1", "A5"))
    assert remaining == [("A1", 1), ("A5", 0), ("A5", 1), ("A5", 2)]
    msg = train_session_stop_message("A5", 0, remaining, when="before")
    assert "before training A5 seed 0" in msg
    assert "remaining A1:1, A5:0, A5:1, A5:2" in msg


def _write_dummy_ckpt(dir: Path, arm: str, seed: int, payload=None):
    from ic041.job3_sessions import checkpoint_name, sha256_file
    dir.mkdir(parents=True, exist_ok=True)
    path = dir / checkpoint_name(arm, seed)
    path.write_bytes(payload if payload is not None else f"{arm}:{seed}".encode())
    return {"arm": arm, "seed": int(seed), "path": path.name,
            "sha256": sha256_file(path), "bytes": int(path.stat().st_size)}


def _partial_train_bundle(tmp: Path, *, include_a5=False, mismatch_a5_0=False, drop_a5_1_entry=False):
    """Write dummy A1–A4 (and optionally A5) checkpoints + manifest + lr json."""
    ckpt = tmp / "checkpoints"
    rows = []
    for arm in TRAIN_ARMS:
        if arm == "A5" and not include_a5:
            continue
        for seed in SEEDS[arm]:
            rows.append(_write_dummy_ckpt(ckpt, arm, seed))
        (ckpt / f"lr_{arm}.json").write_text(json.dumps({
            "best_lr": 0.001, "best_gate_lr_mult": 1.0,
            "val_l1_by_lr": {"0.001": 0.1},
        }) + "\n")
    if mismatch_a5_0:
        # Change the file after hashing so the manifest no longer matches.
        (ckpt / "A5_seed0.pt").write_bytes(b"corrupted-a5-0")
    if drop_a5_1_entry:
        rows = [r for r in rows if not (r["arm"] == "A5" and r["seed"] == 1)]
    man = {"runs": rows, "adapter_params": 1}
    (ckpt / "checkpoints_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return ckpt, man


def test_resume_skips_matches_retrains_mismatch_and_merges_manifest(tmp_path):
    ckpt, _man = _partial_train_bundle(tmp_path, include_a5=True,
                                       mismatch_a5_0=True, drop_a5_1_entry=True)
    # No recorded A5 LR, so selection is rerun (deterministic) for the retrained seeds.
    (ckpt / "lr_A5.json").unlink()
    from ic041.job3_sessions import sha256_file
    sha_a1_0 = sha256_file(ckpt / "A1_seed0.pt")
    sha_a5_2 = sha256_file(ckpt / "A5_seed2.pt")
    args = _tiny_args(tmp_path, n=16, session="train", resume_checkpoints=True,
                      checkpoint_out=str(ckpt))
    rc = run(args, core=_core(), check_ckpt=False, expected_scenes=16, n_v0=8,
             scorer=_const_scorer(16))
    assert rc == 0
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "train_complete"
    assert "A1:0" in status["resumed_runs"]
    assert "A5:2" in status["resumed_runs"]
    assert "A5:0" in status["trained_runs"]
    assert "A5:1" in status["trained_runs"]
    assert "A5:2" not in status["trained_runs"]
    assert status["remaining_runs"] == []
    assert status["lr_selection"]["A1"]["method"] == "reused"
    assert status["lr_selection"]["A5"]["method"] == "rerun"
    man = json.loads((ckpt / "checkpoints_manifest.json").read_text())
    by = {(r["arm"], r["seed"]): r for r in man["runs"]}
    assert len(man["runs"]) == 24
    assert by[("A1", 0)]["sha256"] == sha_a1_0
    assert by[("A5", 2)]["sha256"] == sha_a5_2
    assert by[("A5", 0)]["sha256"] != sha_a5_2
    assert by[("A5", 0)]["sha256"] != "corrupted"
    assert by[("A5", 1)]["sha256"]
    # The retrained files are real planner checkpoints, not the dummy payloads.
    assert sha256_file(ckpt / "A5_seed0.pt") == by[("A5", 0)]["sha256"]
    log = (tmp_path / "work" / "small" / "log.txt").read_text()
    assert "resumed A1 seed=0 sha256=" in log
    assert "retrain A5 seed=0: sha256=" in log
    assert "retrain A5 seed=1: checkpoint present but incomplete or unreadable" in log


def test_train_session_stop_reports_remaining_runs(tmp_path):
    ckpt, _man = _partial_train_bundle(tmp_path, include_a5=False)
    args = _tiny_args(tmp_path, n=16, session="train", resume_checkpoints=True,
                      checkpoint_out=str(ckpt), session_seconds=100, reserve_seconds=0)
    import tools.run_job3 as rj
    orig = rj.time.time

    def wrapped():
        # After A4 has been recorded as resumed, the next time check is A5.
        status_path = tmp_path / "work" / "small" / "status.json"
        if status_path.is_file():
            try:
                st = json.loads(status_path.read_text())
            except json.JSONDecodeError:
                st = {}
            if "A4:4" in st.get("resumed_runs", []):
                return 10_000.0
        return 0.0

    rj.time.time = wrapped
    try:
        rc = run(args, core=_core(), check_ckpt=False, expected_scenes=16, n_v0=8,
                 scorer=_const_scorer(16))
    finally:
        rj.time.time = orig
    assert rc == 1
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "stopped:session"
    assert status["remaining_runs"] == ["A5:0", "A5:1", "A5:2"]
    assert "A4:4" in status["resumed_runs"]
    assert "A5:0" not in status.get("trained_runs", [])
    assert not (ckpt / "A5_seed0.pt").is_file()
    man = json.loads((ckpt / "checkpoints_manifest.json").read_text())
    assert all(r["arm"] != "A5" for r in man["runs"])
    assert { (r["arm"], r["seed"]) for r in man["runs"] } == {
        (arm, int(s)) for arm in TRAIN_ARMS if arm != "A5" for s in SEEDS[arm]
    }
    log = (tmp_path / "work" / "small" / "log.txt").read_text()
    assert "remaining A5:0, A5:1, A5:2" in log


def test_resume_checkpoints_is_on_by_default():
    args = parse_args([
        "--work", str(REPO / "out" / "parse_only"), "--session", "train",
        "--allow-cpu", "--ic041-dir", str(REPO), "--skip-stream",
    ])
    assert args.resume_checkpoints is True
    args = parse_args([
        "--work", str(REPO / "out" / "parse_only"), "--session", "train",
        "--allow-cpu", "--ic041-dir", str(REPO), "--skip-stream",
        "--no-resume-checkpoints",
    ])
    assert args.resume_checkpoints is False


def _complete_blob(arm="A1", seed=0):
    return {
        "state_dict": {"w": torch.zeros(3)},
        "arm": arm,
        "seed": int(seed),
        "cfg": {"arm": arm, "seed": int(seed), "lr": 0.001, "epochs": 1},
    }


def test_load_expected_ckpt_shas_and_accept_existing(tmp_path):
    a1 = tmp_path / "A1_seed0.pt"
    atomic_torch_save(_complete_blob("A1", 0), a1)
    from ic041.job3_sessions import sha256_file
    sha = sha256_file(a1)
    pin = tmp_path / "expected.txt"
    pin.write_text(f"# comment\n{sha}  A1_seed0.pt\n")
    shas = load_expected_ckpt_shas(pin)
    assert shas[("A1", 0)] == sha

    rec, reason = accept_existing_checkpoint(a1, "A1", 0, manifest={"runs": []}, expected_shas=shas)
    assert reason == "match_expected" and rec["sha256"] == sha

    rec, reason = accept_existing_checkpoint(
        a1, "A1", 0, manifest={"runs": [{"arm": "A1", "seed": 0, "sha256": "0" * 64}]},
        expected_shas={("A1", 0): "0" * 64},
    )
    assert rec is None and reason == "sha256_mismatch"

    # Stale manifest (no entry): a complete file is accepted and its sha recorded.
    rec, reason = accept_existing_checkpoint(a1, "A1", 0, manifest={"runs": []}, expected_shas=None)
    assert reason == "loaded_complete" and rec["sha256"] == sha

    # Manifest match still wins when there is no expected pin.
    rec, reason = accept_existing_checkpoint(
        a1, "A1", 0, manifest={"runs": [{"arm": "A1", "seed": 0, "sha256": sha}]},
        expected_shas=None,
    )
    assert reason == "match_manifest"

    junk = tmp_path / "A1_seed1.pt"
    junk.write_bytes(b"not-a-checkpoint")
    rec, reason = accept_existing_checkpoint(junk, "A1", 1, manifest={"runs": []})
    assert rec is None and reason == "incomplete"
    ok, detail = checkpoint_is_complete(junk)
    assert ok is False


def test_atomic_writes_replace_a_complete_file(tmp_path):
    dest = tmp_path / "A1_seed0.pt"
    atomic_write_text(dest, "one\n")
    assert dest.read_text() == "one\n"
    assert not (tmp_path / "A1_seed0.pt.tmp").is_file()
    atomic_torch_save(_complete_blob(), dest)
    assert dest.is_file() and dest.stat().st_size > 0
    assert not list(tmp_path.glob("*.tmp"))
    ok, sha = checkpoint_is_complete(dest)
    assert ok and len(sha) == 64


def test_existing_run_score_ok_requires_both_files_and_length(tmp_path):
    rec = write_run_score(tmp_path, "A1", 0, {"per_scene": np.arange(8, dtype=np.float64)}, 8)
    got, ps = existing_run_score_ok(tmp_path, "A1", 0, 8)
    assert got["overall_pdms"] == rec["overall_pdms"] and len(ps) == 8
    assert existing_run_score_ok(tmp_path, "A1", 0, 16)[0] is None
    (tmp_path / "scores_A1_seed0.npz").unlink()
    assert existing_run_score_ok(tmp_path, "A1", 0, 8)[0] is None


def test_mid_seed_train_state_resumes_remaining_epochs():
    core = PlannerCore(d_model=32, d_ffn=64, num_layers=1, num_head=4).eval()
    rng = np.random.default_rng(0)
    def pack(n, seed):
        tok = rng.normal(size=(n, 3, 16, 32)).astype(np.float16)
        status = np.zeros((n, 8), np.float32)
        status[np.arange(n), rng.integers(0, 3, n)] = 1
        gt = np.zeros((n, 8, 3), np.float32)
        gt[:, :, 0] = np.linspace(1, 8, 8)[None]
        return {"tokens": tok, "status": status, "gt": gt, "log_name": np.array([f"l{i}" for i in range(n)])}
    tr, va = pack(32, 0), pack(16, 1)
    cfg = TrainConfig(arm="A2", seed=0, lr=1e-3, epochs=2, batch_size=16)
    states = []
    r1 = train_arm(core, tr, va, cfg, after_epoch=states.append)
    assert len(states) == 2 and states[0]["epoch"] == 1
    # Replay from the epoch-1 state: the second epoch must run once more.
    states2 = []
    r2 = train_arm(core, tr, va, cfg, resume_state=states[0], after_epoch=states2.append)
    assert [s["epoch"] for s in states2] == [2]
    assert len(r2["history"]) == 2
    assert r2["history"][0]["epoch"] == 1
    assert r2["n_trainable"] == r1["n_trainable"]


def test_resume_uses_expected_sha_when_manifest_is_stale(tmp_path):
    args_t = _tiny_args(tmp_path, n=16, session="train", no_resume_checkpoints=True)
    assert run(args_t, core=_core(), check_ckpt=False, expected_scenes=16, n_v0=8,
               scorer=_const_scorer(16)) == 0
    ckpt = tmp_path / "work" / "checkpoints"
    from ic041.job3_sessions import sha256_file, checkpoint_name
    rows = []
    lines = []
    for arm in TRAIN_ARMS:
        for seed in SEEDS[arm]:
            path = ckpt / checkpoint_name(arm, seed)
            sha = sha256_file(path)
            lines.append(f"{sha}  {path.name}")
            # Stale manifest: only through A2 seed 3, as on the interrupted volume.
            if arm in ("A1", "A1b") or (arm == "A2" and int(seed) <= 3):
                rows.append({"arm": arm, "seed": int(seed), "path": path.name, "sha256": sha,
                             "bytes": int(path.stat().st_size)})
    (ckpt / "checkpoints_manifest.json").write_text(json.dumps({"runs": rows, "adapter_params": 1}, indent=1) + "\n")
    pin = tmp_path / "expected_ckpt_sha256.txt"
    pin.write_text("\n".join(lines) + "\n")
    args = _tiny_args(tmp_path, n=16, session="train", checkpoint_out=str(ckpt),
                      expected_ckpt_sha=str(pin))
    rc = run(args, core=_core(), check_ckpt=False, expected_scenes=16, n_v0=8,
             scorer=_const_scorer(16))
    assert rc == 0
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "train_complete"
    assert status["trained_runs"] == []
    assert "A2:4" in status["resumed_runs"]
    assert "A3:0" in status["resumed_runs"]
    assert "A4:4" in status["resumed_runs"]
    assert "A5:2" in status["resumed_runs"]
    assert len(status["resumed_runs"]) == 24
    log = (tmp_path / "work" / "small" / "log.txt").read_text()
    assert "via=match_expected" in log
    man = json.loads((ckpt / "checkpoints_manifest.json").read_text())
    assert len(man["runs"]) == 24


def test_s1_scores_without_a4_a5_or_train_complete(tmp_path):
    args_t = _tiny_args(tmp_path, n=16, session="train", no_resume_checkpoints=True)
    assert run(args_t, core=_core(), check_ckpt=False, expected_scenes=16, n_v0=8,
               scorer=_const_scorer(16)) == 0
    src = tmp_path / "work" / "checkpoints"
    s1_ckpt = tmp_path / "s1_ckpts"
    s1_ckpt.mkdir()
    from ic041.job3_sessions import sha256_file, checkpoint_name, SCORE_SESSION_RUNS
    s1_trained = [(a, s) for a, s in SCORE_SESSION_RUNS["S1"] if a != "A0"]
    lines = []
    for arm, seed in s1_trained:
        path = src / checkpoint_name(arm, seed)
        dest = s1_ckpt / path.name
        dest.write_bytes(path.read_bytes())
        lines.append(f"{sha256_file(dest)}  {dest.name}")
    # Deliberately no manifest, no lr_A4/lr_A5, no A4/A5 checkpoints, no train_complete status.
    assert not (s1_ckpt / "A4_seed0.pt").is_file()
    assert not (s1_ckpt / "A5_seed0.pt").is_file()
    pin = s1_ckpt / "expected_ckpt_sha256.txt"
    pin.write_text("\n".join(lines) + "\n")
    args = parse_args([
        "--work", str(tmp_path / "score_work"),
        "--scratch", str(tmp_path / "scratch"),
        "--navtest-features", str(tmp_path / "nav"),
        "--train-features", str(tmp_path / "train"),
        "--checkpoint-path", str(tmp_path / "dummy.ckpt"),
        "--checkpoint-dir", str(s1_ckpt),
        "--expected-ckpt-sha", str(pin),
        "--session", "score",
        "--score-runs", "S1",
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
    small = tmp_path / "score_work" / "small"
    status = json.loads((small / "status.json").read_text())
    assert status["final"] == "score_complete"
    assert "train_complete" not in json.dumps(status)
    for arm, seed in SCORE_SESSION_RUNS["S1"]:
        assert (small / f"scores_{arm}_seed{seed}.json").is_file()
        assert (small / f"scores_{arm}_seed{seed}.npz").is_file()
    assert not (small / "scores_A4_seed0.json").is_file()
    assert not (small / "scores_A5_seed0.json").is_file()
    assert not (small / "decision.json").is_file()
    log = (small / "log.txt").read_text()
    assert "A4" not in log or "loaded A4" not in log
    assert "loaded A5" not in log

    # Restart: verified score tables are skipped, no A4/A5 required.
    rc2 = run(args, core=_core(), check_ckpt=False, expected_scenes=16, n_v0=8,
              scorer=_const_scorer(16, 12.0))
    assert rc2 == 0
    status2 = json.loads((small / "status.json").read_text())
    assert status2["final"] == "score_complete"
    resumed = status2.get("resumed_score_runs") or []
    assert len(resumed) == len(SCORE_SESSION_RUNS["S1"])
    log2 = (small / "log.txt").read_text()
    assert "resumed V2 from v2.json" in log2
    # Existing tables must not be overwritten by the new scorer value.
    rec = json.loads((small / "scores_A0_seed0.json").read_text())
    assert rec["overall_pdms"] == 89.0


def test_merge_builds_decision_from_a0_a4_without_a5(tmp_path):
    """CPU merge smoke: A0–A4 synthetic official tables, A5 absent, decision.json written."""
    n = 16
    labels = ["TURN"] * 8 + ["OTHER"] * 8
    s1, s2a4 = tmp_path / "m1" / "small", tmp_path / "m2" / "small"
    s1.mkdir(parents=True)
    s2a4.mkdir(parents=True)
    required = decision_runs(SEEDS)
    assert all(arm != "A5" for arm, _ in required)
    for i, (arm, seed) in enumerate(required):
        dest = s1 if arm != "A4" else s2a4
        base = 90.0 if arm == "A2" else 80.0
        write_run_score(dest, arm, seed, {"per_scene": np.full(n, base), "components": {"NC": 1.0}}, n)
    assert not (s1 / "scores_A5_seed0.json").is_file()
    assert not (s2a4 / "scores_A5_seed0.json").is_file()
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
    dest = tmp_path / "merge_work" / "small" / "decision.json"
    assert dest.is_file()
    decision = json.loads(dest.read_text())
    assert decision["verdict"] in ("KILL", "GO", "INCONCLUSIVE")
    assert decision["A5_run"] is False
    assert decision["A5_status"] == "not_run"
    assert "does not use A5" in decision["A5_note"]
    assert decision["predicted_effects"]["P4_subset_A5_minus_A2_ge_0.5"] is None
    # The rule itself still ran: A2 vs A1best, A4, and A0 are present.
    assert "G" in decision and "m_A4" in decision and "overall_A0" in decision
    status = json.loads((tmp_path / "merge_work" / "small" / "status.json").read_text())
    assert status["final"] == "complete"
    log = (tmp_path / "merge_work" / "small" / "log.txt").read_text()
    assert "A5 not run" in log


def test_merge_accepts_partial_a3_and_marks_p5_provisional(tmp_path):
    """A3 seeds 1–2 missing must not block the section 10 decision; P5 is provisional."""
    n = 16
    labels = ["TURN"] * 8 + ["OTHER"] * 8
    s1 = tmp_path / "m1" / "small"
    s2 = tmp_path / "m2" / "small"
    s1.mkdir(parents=True)
    s2.mkdir(parents=True)
    required = [r for r in decision_runs(SEEDS) if r[0] != "A3"]
    required.append(("A3", 0))
    for arm, seed in required:
        dest = s2 if arm == "A4" else s1
        base = 90.0 if arm == "A2" else 80.0
        write_run_score(dest, arm, seed, {"per_scene": np.full(n, base), "components": {"NC": 1.0}}, n)
    assert not (s1 / "scores_A3_seed1.json").is_file()
    assert not (s1 / "scores_A3_seed2.json").is_file()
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
    assert decision["verdict"] in ("KILL", "GO", "INCONCLUSIVE")
    assert decision["A3_status"] == "partial"
    assert decision["A3_n_seeds"] == 1
    assert decision["A3_seeds_scored"] == [0]
    assert decision["P5_provisional"] is True
    assert "provisional" in decision["A3_note"]
    # Rule inputs remain present.
    assert "G" in decision and "s_star" in decision and "m_A4" in decision
    status = json.loads((tmp_path / "merge_work" / "small" / "status.json").read_text())
    assert status["final"] == "complete"
