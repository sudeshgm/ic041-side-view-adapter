"""CPU tests for Job 3 constants, the V0/V2 gate, and stream/session stop rules."""
import json
from pathlib import Path

import numpy as np
import torch

from ic041.data import SHARD_KEYS
from ic041.planner import PlannerCore
from tools.plan_navtest import (
    JOB2_V5_STREAM_BYTES, JOB2_V5_HEAD_BYTES, LOCKED_AFTER_V4_BYTES, LOCKED_AFTER_V5_BYTES,
    STUDY_REMAINING_BYTES, JOB3_STREAM_LIMIT_BYTES, JOB3_PLANNED_STREAM_BYTES,
    SCORING_ASSETS_BYTES, META_BYTES, METRIC_CACHE_BYTES, MAPS_BYTES,
)
from tools.run_job3 import (
    JOB3_STREAM_LIMIT_BYTES as RUN_CAP, TRAIN_ARMS, SEEDS, METRIC_CACHE_SHA256,
    METRIC_CACHE_BYTES as RUN_CACHE_BYTES, MAPS_BYTES as RUN_MAPS_BYTES,
    JOB3_V1_STREAM_BYTES, JOB3_V2_STREAM_BYTES, JOB3_V3_STREAM_BYTES, JOB3_V5_STREAM_BYTES, JOB3_V6_CACHE_STREAM_BYTES, STUDY_CAP_BYTES, STUDY_CAP_BYTES_AFTER_V5,
    pack_small, sha256_file, run_training_smoke,
    PREREG_S7_READING_RULE, PREREG_S7_VERDICT_CLAUSE,
    attach_analysis, gate_before_training, main,
    make_job3_stream_hook, parse_args, resolve_feature_dir, resolve_stream_limit_bytes,
    run, stream_allows,
)


REPO = Path(__file__).resolve().parents[1]


def test_job3_byte_constants_keep_the_study_at_304_gb():
    assert JOB2_V5_STREAM_BYTES == 129_081_644_427
    assert JOB2_V5_STREAM_BYTES == META_BYTES + JOB2_V5_HEAD_BYTES + 127_882_665_618
    assert JOB2_V5_HEAD_BYTES == 316_600_320 + 406_343_680
    assert LOCKED_AFTER_V5_BYTES == LOCKED_AFTER_V4_BYTES + JOB2_V5_STREAM_BYTES == 301_743_149_354
    assert STUDY_REMAINING_BYTES == 304_000_000_000 - LOCKED_AFTER_V5_BYTES == 2_256_850_646
    assert SCORING_ASSETS_BYTES == METRIC_CACHE_BYTES + MAPS_BYTES == 4_153_507_771
    assert JOB3_PLANNED_STREAM_BYTES == SCORING_ASSETS_BYTES
    assert JOB3_STREAM_LIMIT_BYTES == SCORING_ASSETS_BYTES + STUDY_REMAINING_BYTES == 6_410_358_417
    assert RUN_CAP == JOB3_STREAM_LIMIT_BYTES
    assert (160.8e9 + 3.72e9 + 1_076_034_809 + 1_053_366_009 + 1_065_787_129
            + 792_809_209 + JOB2_V5_STREAM_BYTES + 4_153_507_771 + STUDY_REMAINING_BYTES) == 304_000_000_000
    plan = json.loads((REPO / "evidence/navtest_plan.json").read_text())
    b = plan["budget"]
    assert b["job2_v5_streamed_bytes"] == JOB2_V5_STREAM_BYTES
    assert b["job3_stream_limit_bytes"] == JOB3_STREAM_LIMIT_BYTES
    assert abs(b["study_identity_after_v5_gb"] - 304.0) < 1e-9
    # Job 3 v1 billed the scoring assets once (no retries). The per-run cap is unchanged;
    # the study total rises by that measured bill.
    assert JOB3_V1_STREAM_BYTES == 4_153_507_771 == SCORING_ASSETS_BYTES
    assert JOB3_V2_STREAM_BYTES == 4_153_507_771 == SCORING_ASSETS_BYTES
    assert JOB3_V3_STREAM_BYTES == 4_153_507_771 == SCORING_ASSETS_BYTES
    assert JOB3_V5_STREAM_BYTES == 4_153_507_771 == SCORING_ASSETS_BYTES
    assert STUDY_CAP_BYTES_AFTER_V5 == 304_000_000_000
    # v4 billed 0 B. v5 billed the scoring assets once more. Session C (v6) billed them
    # once more and packed the kernel output; the per-run cap is unchanged.
    assert JOB3_V6_CACHE_STREAM_BYTES == 4_153_507_771 == SCORING_ASSETS_BYTES
    assert STUDY_CAP_BYTES == (
        304_000_000_000 + JOB3_V1_STREAM_BYTES + JOB3_V2_STREAM_BYTES
        + JOB3_V3_STREAM_BYTES + JOB3_V5_STREAM_BYTES + JOB3_V6_CACHE_STREAM_BYTES
    ) == 324_767_538_855
    assert RUN_CAP == JOB3_STREAM_LIMIT_BYTES == 6_410_358_417
    # A later session that attaches C must count those bytes against the cap.
    assert not stream_allows(JOB3_V6_CACHE_STREAM_BYTES, SCORING_ASSETS_BYTES, RUN_CAP)
    assert stream_allows(JOB3_V6_CACHE_STREAM_BYTES, 0, RUN_CAP)
    # A full extra metric_cache after a fully billed failed attempt does not also leave room for the maps.
    assert METRIC_CACHE_BYTES + MAPS_BYTES + METRIC_CACHE_BYTES > JOB3_STREAM_LIMIT_BYTES


def test_job3_stream_limit_is_the_exact_byte_constant():
    assert resolve_stream_limit_bytes() == 6_410_358_417
    assert resolve_stream_limit_bytes(stream_limit_gb=6.410358417) == 6_410_358_417
    assert resolve_stream_limit_bytes(stream_limit_bytes=6_410_358_417) == 6_410_358_417
    assert resolve_stream_limit_bytes() != int(round(6.410 * 1e9))
    assert stream_allows(0, SCORING_ASSETS_BYTES, RUN_CAP)
    assert stream_allows(0, RUN_CAP, RUN_CAP)
    assert not stream_allows(0, RUN_CAP + 1, RUN_CAP)
    assert not stream_allows(SCORING_ASSETS_BYTES, METRIC_CACHE_BYTES, RUN_CAP)


def test_a6_is_excluded_and_seeds_match_prereg():
    assert "A6" not in TRAIN_ARMS
    assert TRAIN_ARMS == ("A1", "A1b", "A2", "A3", "A4", "A5")
    assert SEEDS["A1"] == (0, 1, 2, 3, 4)
    assert SEEDS["A2"] == (0, 1, 2, 3, 4)
    assert SEEDS["A4"] == (0, 1, 2, 3, 4)
    assert SEEDS["A1b"] == (0, 1, 2)
    assert SEEDS["A3"] == (0, 1, 2)
    assert SEEDS["A5"] == (0, 1, 2)
    assert METRIC_CACHE_SHA256 == "9107c2ce88e62e75c2e5cbdcf5d8417a6ebb4acdc4ff1c4caa850a27239d88d5"
    assert RUN_CACHE_BYTES == 3_182_510_080
    assert RUN_MAPS_BYTES == 970_997_691


def test_gate_blocks_training_when_v0_or_v2_fails_or_is_incomplete():
    assert gate_before_training(True, True)["proceed"] is True
    g0 = gate_before_training(False, True)
    assert g0["proceed"] is False and g0["verdict"] == "INVALID" and g0["stop"] == "stopped:V0"
    g2 = gate_before_training(True, False)
    assert g2["proceed"] is False and g2["verdict"] == "INVALID" and g2["stop"] == "stopped:V2"
    inc = gate_before_training(True, None)
    assert inc["proceed"] is False and inc["verdict"] == "INCONCLUSIVE"


def _write_shards(dir: Path, n: int, prefix: str, seed: int = 0):
    dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    data = {
        "tokens": rng.standard_normal((n, 3, 128, 256)).astype(np.float16),
        "status": rng.standard_normal((n, 8)).astype(np.float32),
        "gt": rng.standard_normal((n, 8, 3)).astype(np.float32),
        "front_traj": rng.standard_normal((n, 8, 3)).astype(np.float32),
        "ego_pose": np.zeros((n, 3), dtype=np.float32),
        "token": np.array([f"{prefix}{i:016x}" for i in range(n)]),
        "log_name": np.array([f"log{i // 4}" for i in range(n)]),
        "map_location": np.array(["us-ma-boston"] * n),
    }
    assert set(data) == set(SHARD_KEYS)
    np.savez(dir / f"{prefix}00.npz", **data)
    return dir


def _args(tmp: Path, n=32, session_seconds=3600, skip_stream=True, cap=None, skip_env_gate=True, skip_smoke=True):
    nav = _write_shards(tmp / "nav", n, "pass01_")
    tr = tmp / "train"
    _write_shards(tr, 16, "train_", seed=1)
    _write_shards(tr, 8, "val_", seed=2)
    ckpt = tmp / "dummy.ckpt"
    ckpt.write_bytes(b"not-a-real-checkpoint")
    cli = [
        "--work", str(tmp / "work"),
        "--scratch", str(tmp / "scratch"),
        "--navtest-features", str(nav),
        "--train-features", str(tr),
        "--checkpoint-path", str(ckpt),
        "--session-seconds", str(session_seconds),
        "--reserve-seconds", "0",
        "--allow-cpu",
        "--ic041-dir", str(REPO),
    ]
    if skip_stream:
        cli.append("--skip-stream")
    if skip_env_gate:
        cli.append("--skip-env-gate")
    if skip_smoke:
        cli.append("--skip-smoke")
    if cap is not None:
        cli.extend(["--stream-limit-bytes", str(cap)])
    return parse_args(cli)


def _core():
    torch.manual_seed(0)
    core = PlannerCore()
    core.eval()
    return core


def test_run_stops_before_training_when_v0_fails(tmp_path):
    args = _args(tmp_path, n=32)
    rc = run(
        args, core=_core(), check_ckpt=False, expected_scenes=32, n_v0=8,
        v0_override={"pass": False, "reason": "synthetic fail",
                     "n_scenes": 8, "max_abs_diff_a2": 1.0, "max_abs_diff_a3": 0.0},
    )
    assert rc == 1
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "stopped:V0"
    assert "train_A1" not in status["phases_done"]
    assert not list((tmp_path / "work" / "small").glob("lr_*.json"))
    validity = json.loads((tmp_path / "work" / "small" / "validity.json").read_text())
    assert validity["gate"]["verdict"] == "INVALID"


def test_run_stops_before_training_when_v2_fails(tmp_path):
    args = _args(tmp_path, n=32)

    def scorer(traj):
        return {"overall_pdms": 80.0, "n_scenes": traj.shape[0],
                "components": {"NC": 1.0}}

    rc = run(args, core=_core(), check_ckpt=False, expected_scenes=32, n_v0=8, scorer=scorer)
    assert rc == 1
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "stopped:V2"
    assert "V0" in status["phases_done"]
    assert "train_A1" not in status["phases_done"]
    assert not list((tmp_path / "work" / "small").glob("lr_*.json"))
    v2 = json.loads((tmp_path / "work" / "small" / "v2.json").read_text())
    assert v2["pass"] is False
    assert v2["overall_pdms"] == 80.0


def test_run_v0_then_v2_pass_can_stop_before_trained_arms(tmp_path):
    args = _args(tmp_path, n=32)

    def scorer(traj):
        return {"overall_pdms": 89.0, "n_scenes": traj.shape[0],
                "components": {"NC": 1.0, "DAC": 1.0, "EP": 0.8, "TTC": 1.0, "C": 1.0}}

    rc = run(args, core=_core(), check_ckpt=False, expected_scenes=32, n_v0=8,
             scorer=scorer, stop_after="V2")
    assert rc == 0
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "gates_passed"
    assert status["phases_done"] == ["V0", "V2"]
    assert "train_A1" not in status["phases_done"]
    v0 = json.loads((tmp_path / "work" / "small" / "v0.json").read_text())
    v2 = json.loads((tmp_path / "work" / "small" / "v2.json").read_text())
    assert v0["pass"] is True
    assert v2["pass"] is True


def test_session_loss_stops_and_does_not_restart(tmp_path):
    args = _args(tmp_path, n=32, session_seconds=0)
    rc = run(args, core=_core(), check_ckpt=False, expected_scenes=32, n_v0=8)
    assert rc == 1
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "stopped:session"
    assert "train_A1" not in status["phases_done"]
    log = (tmp_path / "work" / "small" / "log.txt").read_text()
    assert "silently restart" in log or "do not restart" in log or "do not silently restart" in log


def test_stream_cap_stops_before_an_asset_that_would_overflow(tmp_path):
    args = _args(tmp_path, n=32, skip_stream=False, cap=METRIC_CACHE_BYTES - 1)
    billed = []

    def hook(url, dest, size, sha):
        billed.append(size)
        dest.write_bytes(b"partial")
        return size

    rc = run(args, core=_core(), check_ckpt=False, expected_scenes=32, n_v0=8, stream_hook=hook)
    assert rc == 1
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "stopped:stream_limit"
    assert billed == []  # refused before the first asset
    assert status["streamed_bytes"] == 0
    assert "V0" in status["phases_done"]  # V0 needs only features + checkpoint
    assert "train_A1" not in status["phases_done"]
    tarball = tmp_path / "work" / "small_outputs.tar.gz"
    assert tarball.is_file()


def test_run_meta_records_operator_kernel_slugs(tmp_path):
    args = _args(tmp_path, n=32)
    args.navtest_kernel_slug = "owner/ic041-job2-extract-v5"
    args.train_kernel_slug = "owner/ic041-job1-extract-v3"

    def scorer(traj):
        return {"overall_pdms": 89.0, "n_scenes": traj.shape[0],
                "components": {"NC": 1.0, "DAC": 1.0, "EP": 0.8, "TTC": 1.0, "C": 1.0}}

    rc = run(args, core=_core(), check_ckpt=False, expected_scenes=32, n_v0=8,
             scorer=scorer, stop_after="V2")
    assert rc == 0
    meta = json.loads((tmp_path / "work" / "small" / "run_meta.json").read_text())
    assert meta["inputs"]["navtest_kernel_slug"] == "owner/ic041-job2-extract-v5"
    assert meta["inputs"]["train_kernel_slug"] == "owner/ic041-job1-extract-v3"


def test_production_requires_assert_head_equal_to_checkout_and_kernel_slugs(tmp_path):
    args = _args(tmp_path, n=32)
    args.allow_cpu = False
    args.assert_head = None
    rc = run(args, core=_core(), check_ckpt=False, expected_scenes=32, n_v0=8)
    assert rc == 1
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "stopped:head_pin"

    import subprocess
    head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    args.assert_head = "deadbeef" * 5
    # 40 hex-ish dummy; mismatch
    rc = run(args, core=_core(), check_ckpt=False, expected_scenes=32, n_v0=8)
    assert rc == 1
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "stopped:head_mismatch"

    args.assert_head = head
    rc = run(args, core=_core(), check_ckpt=False, expected_scenes=32, n_v0=8)
    assert rc == 1
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "stopped:kernel_slug"



def test_main_wires_verified_curl_stream_hook(monkeypatch, tmp_path):
    seen = {}

    def fake_run(args, **kw):
        seen["hook"] = kw.get("stream_hook")
        seen["args"] = args
        return 0

    monkeypatch.setattr("tools.run_job3.run", fake_run)
    nav = _write_shards(tmp_path / "nav", 8, "pass01_")
    tr = tmp_path / "train"
    _write_shards(tr, 4, "train_", seed=1)
    _write_shards(tr, 4, "val_", seed=2)
    ckpt = tmp_path / "dummy.ckpt"
    ckpt.write_bytes(b"x")
    rc = main([
        "--work", str(tmp_path / "work"),
        "--scratch", str(tmp_path / "scratch"),
        "--navtest-features", str(nav),
        "--train-features", str(tr),
        "--checkpoint-path", str(ckpt),
        "--allow-cpu",
        "--ic041-dir", str(REPO),
        # production path: no --skip-stream
    ])
    assert rc == 0
    hook = seen["hook"]
    assert hook is not None
    assert getattr(hook, "job3_verified", False) is True
    assert hook.max_attempts == 3
    assert hook.cap == RUN_CAP
    # The hook is the netstream verified-curl path (mock curl).
    from ic041 import netstream as N
    dest = tmp_path / "maps.zip"
    body = b"maps-bytes"
    digest = __import__("hashlib").sha256(body).hexdigest()

    def fake_curl(url, dest_path, retry=0, retry_delay=0):
        dest_path = Path(dest_path)
        dest_path.write_bytes(body)
        return {"returncode": 0, "bytes": len(body), "sha256": digest, "stderr": "",
                "cmd": N.curl_args(0, 0) + ["-o", str(dest_path), url]}

    monkeypatch.setattr(N, "_curl_download", fake_curl)
    billed = hook("https://example.test/maps.zip", dest, len(body), None, already_streamed=0, reserved_after=0)
    assert billed == len(body)
    assert dest.read_bytes() == body
    assert "--http1.1" in N.curl_args(0, 0)


def test_v0_runs_before_navtest_scene_count_stop(tmp_path):
    """Wrong navtest count must not skip V0; it stops as V2 after V0 has run."""
    args = _args(tmp_path, n=16)
    rc = run(args, core=_core(), check_ckpt=False, expected_scenes=32, n_v0=8)
    assert rc == 1
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "stopped:V2"
    assert "V0" in status["phases_done"]
    v0 = json.loads((tmp_path / "work" / "small" / "v0.json").read_text())
    assert v0["pass"] is True
    v2 = json.loads((tmp_path / "work" / "small" / "v2.json").read_text())
    assert v2["pass"] is False


def test_resolve_feature_dir_accepts_both_kaggle_mount_forms(tmp_path):
    # Flat private/ (still accepted) under one mount form at a time, so the match is unique.
    notebooks = tmp_path / "notebooks" / "hiddenslave" / "ic041-job2-extract-v5" / "private"
    short = tmp_path / "short" / "ic041-job2-extract-v5" / "private"
    _write_shards(notebooks, 4, "pass01_")
    _write_shards(short, 4, "pass01_")
    d1 = resolve_feature_dir(None, "hiddenslave/ic041-job2-extract-v5", "navtest",
                             input_prefixes=(str(tmp_path / "notebooks"),))
    assert d1 == notebooks
    d2 = resolve_feature_dir(None, "hiddenslave/ic041-job2-extract-v5", "navtest",
                             input_prefixes=(str(tmp_path / "short"),))
    assert d2 == short
    train_root = tmp_path / "notebooks" / "hiddenslave" / "ic041-job1-extract" / "private"
    _write_shards(train_root, 4, "train_", seed=1)
    _write_shards(train_root, 2, "val_", seed=2)
    d3 = resolve_feature_dir(str(tmp_path / "notebooks" / "hiddenslave" / "ic041-job1-extract"),
                             "hiddenslave/ic041-job1-extract", "train",
                             input_prefixes=(str(tmp_path / "notebooks"),))
    assert d3 == train_root
    try:
        resolve_feature_dir(None, "no-such/kernel", "navtest",
                            input_prefixes=(str(tmp_path / "notebooks"),))
        raise AssertionError("expected FileNotFoundError")
    except FileNotFoundError as e:
        assert "not found" in str(e).lower() or "Tried:" in str(e)


def test_resolve_feature_dir_nested_job1_job2_private_on_both_mount_forms(tmp_path):
    """Jobs 1/2 wrote work/job1/private and work/job2/private; both Kaggle mount forms must find them."""
    nb2 = (tmp_path / "notebooks" / "hiddenslave" / "ic041-job2-extract-v5" / "job2" / "private")
    short2 = tmp_path / "short" / "ic041-job2-extract-v5" / "job2" / "private"
    _write_shards(nb2, 4, "pass01_")
    _write_shards(short2, 4, "pass01_")
    # SHA256SUMS sits in the sibling small/ directory, as write_sums(small, private) does.
    import hashlib
    shard = next(nb2.glob("pass01_*.npz"))
    digest = hashlib.sha256(shard.read_bytes()).hexdigest()
    (nb2.parent / "small").mkdir(parents=True, exist_ok=True)
    (nb2.parent / "small" / "SHA256SUMS.txt").write_text(f"{digest}  {shard.name}\n")

    d1 = resolve_feature_dir(None, "hiddenslave/ic041-job2-extract-v5", "navtest",
                             input_prefixes=(str(tmp_path / "notebooks"),))
    assert d1 == nb2
    d2 = resolve_feature_dir(None, "hiddenslave/ic041-job2-extract-v5", "navtest",
                             input_prefixes=(str(tmp_path / "short"),))
    assert d2 == short2
    # Mount root passed as --navtest-features also finds job2/private.
    d1b = resolve_feature_dir(str(tmp_path / "notebooks" / "hiddenslave" / "ic041-job2-extract-v5"),
                              None, "navtest")
    assert d1b == nb2

    from tools.run_job3 import verify_shard_manifest, NAVTEST_FEATURE_GLOBS
    man = verify_shard_manifest(nb2, NAVTEST_FEATURE_GLOBS)
    assert man is not None and shard.name in man["checked"]

    nb1 = (tmp_path / "notebooks" / "hiddenslave" / "ic041-job1-extract" / "job1" / "private")
    short1 = tmp_path / "short" / "ic041-job1-extract" / "job1" / "private"
    _write_shards(nb1, 4, "train_", seed=1)
    _write_shards(nb1, 2, "val_", seed=2)
    _write_shards(short1, 4, "train_", seed=1)
    _write_shards(short1, 2, "val_", seed=2)
    d3 = resolve_feature_dir(None, "hiddenslave/ic041-job1-extract", "train",
                             input_prefixes=(str(tmp_path / "notebooks"),))
    assert d3 == nb1
    d4 = resolve_feature_dir(None, "hiddenslave/ic041-job1-extract", "train",
                             input_prefixes=(str(tmp_path / "short"),))
    assert d4 == short1


def test_resolve_feature_dir_fails_when_two_private_dirs_match(tmp_path):
    root = tmp_path / "mount" / "ic041-job2-extract-v5"
    _write_shards(root / "private", 4, "pass01_")
    _write_shards(root / "job2" / "private", 4, "pass01_")
    try:
        resolve_feature_dir(str(root), None, "navtest")
        raise AssertionError("expected ValueError for an ambiguous match")
    except ValueError as e:
        assert "ambiguous" in str(e).lower()


def test_missing_features_stop_before_any_stream_bytes(tmp_path):
    """A missing mount must stop with stopped:features_missing and 0 bytes billed."""
    args = _args(tmp_path, n=32, skip_stream=False)
    # Point at an empty mount so resolution fails, while a hook would bill if called.
    empty = tmp_path / "empty_mount"
    empty.mkdir()
    args.navtest_features = str(empty)
    args.train_features = str(empty)
    billed = []

    def hook(url, dest, size, sha):
        billed.append(size)
        dest.write_bytes(b"partial")
        return size

    rc = run(args, core=_core(), check_ckpt=False, expected_scenes=32, n_v0=8, stream_hook=hook)
    assert rc == 1
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "stopped:features_missing"
    assert status["streamed_bytes"] == 0
    assert billed == []


def test_attach_analysis_writes_bootstrap_strata_effects_and_reading_rule():
    from tests.test_train_analysis import make_scores
    from ic041.analysis import decide

    n = 600
    scores, labels = make_scores(n=n, gain_a2=2.0, a4_gain=0.0, a1_gain=0.0, noise=0.05)
    # Put the A2 gain only on even (near) rows so overall subset gain can pass 2×SD
    # while the far stratum does not.
    rng = np.random.default_rng(0)
    near = np.arange(n) % 2 == 0
    # Rebuild A2 so far scenes match A1 (no gain).
    for s in scores["A2"]:
        base_a1 = scores["A1"][s]
        scores["A2"][s] = np.where(near, scores["A2"][s], base_a1)
    navtest = {
        "ego_pose": np.stack([np.where(near, 0.0, 25.0), np.zeros(n), np.zeros(n)], axis=1),
        "map_location": np.array(["us-ma-boston"] * n),
        "token": np.array([f"t{i:04d}" for i in range(n)]),
    }
    train_data = {
        "ego_pose": np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        "map_location": np.array(["us-ma-boston"]),
    }
    decision = decide(scores, labels, validity={"V0": True, "V2": True})
    out = attach_analysis(scores, labels, navtest, train_data, decision)
    d = out["decision"]
    assert d["bootstrap_G"]["n_boot"] == 10_000
    assert d["bootstrap_G"]["ci95"][0] <= d["bootstrap_G"]["G_point"] <= d["bootstrap_G"]["ci95"][1]
    assert d["stratified"]["near"]["n"] > 0 and d["stratified"]["far"]["n"] > 0
    assert "P2_subset_A2_minus_best_in_[0.3,2.5]" in d["predicted_effects"]
    assert d["reading_rule"] == PREREG_S7_READING_RULE
    assert d["reading_rule_applies"] is True
    assert PREREG_S7_VERDICT_CLAUSE in d["verdict_text"]
    assert PREREG_S7_READING_RULE in d["verdict_text"]
    assert len(out["label_rows"]) == n
    assert set(out["label_rows"][0]) == {"token", "label", "map_location", "dist_m", "stratum"}
    counts = out["label_counts"]
    assert set(counts) >= {"TURN", "LCM", "OTHER", "primary_subset", "near", "far", "held_out_map", "n_scenes"}
    assert all(isinstance(counts[k], int) for k in ("TURN", "LCM", "OTHER", "near", "far", "n_scenes"))
    assert out["label_counts"]["n_scenes"] == n


def test_prereg_s7_sentence_is_verbatim():
    prereg = (REPO / "PREREG.md").read_text()
    assert PREREG_S7_READING_RULE in prereg
    assert PREREG_S7_VERDICT_CLAUSE in PREREG_S7_READING_RULE



def test_uncaught_exception_still_writes_status_and_tarball(tmp_path, monkeypatch):
    """A crash after setup still becomes stopped:error and packs small_outputs.tar.gz."""
    args = _args(tmp_path, n=32, skip_stream=True)

    def boom(*_a, **_k):
        raise RuntimeError("injected failure for the top-level handler")

    monkeypatch.setattr("tools.run_job3.run_v0", boom)
    rc = run(args, core=_core(), check_ckpt=False, expected_scenes=32, n_v0=8)
    assert rc == 1
    small = tmp_path / "work" / "small"
    status = json.loads((small / "status.json").read_text())
    assert status["final"] == "stopped:error"
    assert (tmp_path / "work" / "small_outputs.tar.gz").is_file()
    log = (small / "log.txt").read_text()
    assert "injected failure for the top-level handler" in log
    assert "Traceback" in log
    assert status["streamed_bytes"] == 0
    assert (small / "run_meta.json").is_file()


def test_env_gate_failure_bills_zero_bytes_and_packs_tarball(tmp_path):
    from ic041.pdm_score import PDMScoreError
    import tarfile

    args = _args(tmp_path, n=32, skip_stream=False, skip_env_gate=False)
    billed = []

    def hook(url, dest, size, sha):
        billed.append(size)
        dest.write_bytes(b"partial")
        return size

    def bad_gate():
        raise PDMScoreError("No module named 'nuplan'")

    rc = run(
        args, core=_core(), check_ckpt=False, expected_scenes=32, n_v0=8,
        stream_hook=hook, env_gate=bad_gate,
    )
    assert rc == 1
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "stopped:env"
    assert status["streamed_bytes"] == 0
    assert billed == []
    assert "V0" not in status["phases_done"]
    assert "env" not in status["phases_done"]
    env = json.loads((tmp_path / "work" / "small" / "env_gate.json").read_text())
    assert env["pass"] is False
    assert "nuplan" in env["reason"]
    assert env.get("traceback")
    log = (tmp_path / "work" / "small" / "log.txt").read_text()
    assert "nuplan" in log
    tarball = tmp_path / "work" / "small_outputs.tar.gz"
    assert tarball.is_file()
    with tarfile.open(tarball) as tar:
        names = set(tar.getnames())
    assert "status.json" in names
    assert "SHA256SUMS.txt" in names
    assert "env_gate.json" in names


def test_pack_small_includes_sha256sums_over_other_members(tmp_path):
    import tarfile

    small = tmp_path / "small"
    small.mkdir()
    (small / "a.txt").write_text("aaa\n")
    (small / "b.txt").write_text("bbb\n")
    dest = tmp_path / "small_outputs.tar.gz"
    pack_small(small, ["a.txt", "b.txt", "missing.txt"], dest)
    with tarfile.open(dest) as tar:
        names = tar.getnames()
        assert "SHA256SUMS.txt" in names
        assert "a.txt" in names
        assert "b.txt" in names
        assert "missing.txt" not in names
        sums = tar.extractfile("SHA256SUMS.txt").read().decode()
    assert "SHA256SUMS.txt" not in sums.split()[-1] if sums.strip() else True
    lines = {}
    for line in sums.splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        lines[name] = digest
        assert "SHA256SUMS" not in name
    assert lines["a.txt"] == sha256_file(small / "a.txt")
    assert lines["b.txt"] == sha256_file(small / "b.txt")
    assert set(lines) == {"a.txt", "b.txt"}
    # rewrite is consistent
    assert (small / "SHA256SUMS.txt").read_text() == sums


def test_smoke_failure_bills_zero_bytes_and_packs_tarball(tmp_path):
    import tarfile

    args = _args(tmp_path, n=32, skip_stream=False, skip_smoke=False)
    billed = []

    def hook(url, dest, size, sha):
        billed.append(size)
        dest.write_bytes(b"partial")
        return size

    def bad_smoke():
        raise RuntimeError("Expected all tensors to be on the same device, cuda:0 and cpu")

    rc = run(
        args, core=_core(), check_ckpt=False, expected_scenes=32, n_v0=8,
        stream_hook=hook, training_smoke=bad_smoke,
    )
    assert rc == 1
    status = json.loads((tmp_path / "work" / "small" / "status.json").read_text())
    assert status["final"] == "stopped:smoke"
    assert status["streamed_bytes"] == 0
    assert billed == []
    assert "V0" not in status["phases_done"]
    assert "smoke" not in status["phases_done"]
    smoke = json.loads((tmp_path / "work" / "small" / "training_smoke.json").read_text())
    assert smoke["pass"] is False
    assert "cuda:0" in smoke["reason"] or "device" in smoke["reason"]
    assert smoke.get("traceback")
    tarball = tmp_path / "work" / "small_outputs.tar.gz"
    assert tarball.is_file()
    with tarfile.open(tarball) as tar:
        names = set(tar.getnames())
    assert "status.json" in names
    assert "SHA256SUMS.txt" in names
    assert "training_smoke.json" in names


def test_training_smoke_cpu_end_to_end(tmp_path):
    """LR selection (g_lr grid), one truncated-seed epoch per arm, mocked PDM export, verdict, tarball."""
    import tarfile
    from ic041.planner import PlannerCore
    from ic041.subsets import label_scenes
    from tools.run_job3 import synthetic_job3_shards

    torch.manual_seed(0)
    core = PlannerCore(d_model=64, d_ffn=128, num_layers=1, num_head=4).eval()
    work = tmp_path / "smoke"
    rep = run_training_smoke(
        core, device="cpu", work=work, epochs=1, lrs=(1e-3,), seed_cap=1,
        batch_size=8, n_train=16, n_val=8, n_nav=16,
    )
    assert rep["pass"] is True
    assert rep["tarball_exists"] is True
    assert set(rep["arms"]) == {"A1", "A1b", "A2", "A3", "A4", "A5"}
    # A2/A3/A4 try both g_lr multipliers with the single LR.
    by_arm = {r["arm"]: r for r in rep["lr_reports"]}
    for arm in ("A2", "A3", "A4"):
        assert by_arm[arm]["n_hparams"] == 2
    for arm in ("A1", "A1b", "A5"):
        assert by_arm[arm]["n_hparams"] == 1
    dest = Path(rep["tarball"])
    with tarfile.open(dest) as tar:
        names = set(tar.getnames())
    for need in ("decision.json", "metrics.json", "scores_pdms.npz", "bootstrap_G.json",
                 "stratified.json", "predicted_effects.json", "SHA256SUMS.txt",
                 "navtest_stratum_labels.csv"):
        assert need in names, need
    decision = json.loads((work / "small" / "decision.json").read_text())
    assert decision["verdict"] in {"KILL", "GO", "INCONCLUSIVE", "INVALID"}
    # Labels from the synthetic kinematics include a primary subset.
    nav = synthetic_job3_shards(16, 3, "nt", n_tok=128, d_model=64)
    labels = label_scenes(nav["gt"])
    assert "TURN" in set(labels.tolist())
    assert "LCM" in set(labels.tolist())
