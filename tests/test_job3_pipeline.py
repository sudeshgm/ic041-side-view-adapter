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
    gate_before_training, parse_args, resolve_stream_limit_bytes, run, stream_allows,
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


def _args(tmp: Path, n=32, session_seconds=3600, skip_stream=True, cap=None):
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
    assert "V0" not in status["phases_done"]
    assert "train_A1" not in status["phases_done"]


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
