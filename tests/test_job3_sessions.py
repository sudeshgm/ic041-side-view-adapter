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
