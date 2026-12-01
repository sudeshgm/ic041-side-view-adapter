"""CPU unit tests for V0 and V2 on synthetic data. No real features, metric cache, or maps."""
import numpy as np
import pytest
import torch

from ic041.planner import PlannerCore
from ic041.validity import (
    V0_MAX_ABS_DIFF, V0_N_SCENES, V2_N_SCENES, V2_PUBLISHED_PDMS, V2_TOLERANCE,
    run_v0, run_v2, select_v0_indices, v0_report, v2_report,
)


def _traj(n, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.standard_normal((n, 8, 3)).astype(np.float32)
    t[..., 0] += shift
    return t


def test_v0_report_passes_when_both_arms_match_a0_within_tolerance():
    a0 = _traj(V0_N_SCENES)
    tokens = [f"t{i:04d}" for i in range(V0_N_SCENES)]
    r = v0_report(a0, a0 + 1e-6, a0 - 2e-6, tokens=tokens)
    assert r["pass"] is True
    assert r["n_scenes"] == V0_N_SCENES
    assert r["max_abs_diff_a2"] < V0_MAX_ABS_DIFF
    assert r["max_abs_diff_a3"] < V0_MAX_ABS_DIFF
    assert r["tokens"] == tokens


def test_v0_report_fails_when_a2_or_a3_exceeds_tolerance():
    a0 = _traj(V0_N_SCENES)
    bad = a0.copy(); bad[0, 0, 0] += 1e-3
    r2 = v0_report(a0, bad, a0)
    r3 = v0_report(a0, a0, bad)
    assert r2["pass"] is False and r2["max_abs_diff_a2"] >= V0_MAX_ABS_DIFF
    assert r3["pass"] is False and r3["max_abs_diff_a3"] >= V0_MAX_ABS_DIFF


def test_v0_report_refuses_a_subset_count():
    a0 = _traj(16)
    r = v0_report(a0, a0, a0)
    assert r["pass"] is False
    assert "256" in r["reason"]


def test_select_v0_indices_is_deterministic_and_unique():
    tokens = [f"tok{i}" for i in range(400)]
    a = select_v0_indices(tokens)
    b = select_v0_indices(tokens)
    assert len(a) == V0_N_SCENES == 256
    assert len(set(a.tolist())) == 256
    assert np.array_equal(a, b)
    # A different seed must not be required to change the draw, but it may:
    c = select_v0_indices(tokens, seed=1)
    assert len(c) == 256


def _synthetic_data(n=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randn(n, 3, 128, 256, generator=g).numpy().astype(np.float16)
    status = torch.randn(n, 8, generator=g).numpy().astype(np.float32)
    gt = torch.randn(n, 8, 3, generator=g).numpy().astype(np.float32)
    names = np.array([f"{i:016x}" for i in range(n)])
    return {
        "tokens": tokens, "status": status, "gt": gt,
        "token": names, "log_name": names, "map_location": np.array(["us-ma-boston"] * n),
        "front_traj": gt, "ego_pose": np.zeros((n, 3), dtype=np.float32),
    }


def test_run_v0_on_synthetic_untrained_models():
    torch.manual_seed(0)
    core = PlannerCore(); core.eval()
    data = _synthetic_data(32, seed=1)
    r = run_v0(core, data, n_scenes=16, seed=0, device="cpu", batch_size=8)
    assert r["pass"] is True
    assert r["n_scenes"] == 16
    assert r["max_abs_diff_a2"] < V0_MAX_ABS_DIFF
    assert r["max_abs_diff_a3"] < V0_MAX_ABS_DIFF
    assert len(r["tokens"]) == 16


def test_run_v0_fails_if_the_gate_is_forced_open():
    # Sanity: a broken A2 trajectory is caught by v0_report (the runner keeps g=0).
    a0 = _traj(V0_N_SCENES, seed=2)
    a2 = _traj(V0_N_SCENES, shift=0.5, seed=3)
    r = v0_report(a0, a2, a0)
    assert r["pass"] is False


def test_v2_passes_within_one_point_of_published_89():
    for pdms in (89.0, 88.0, 90.0, 88.5, 89.9):
        r = v2_report(pdms, V2_N_SCENES)
        assert r["pass"] is True, pdms
        assert r["abs_diff"] <= V2_TOLERANCE
        assert r["published"] == V2_PUBLISHED_PDMS == 89.0


def test_v2_fails_outside_tolerance():
    r = v2_report(91.0, V2_N_SCENES)
    assert r["pass"] is False
    assert r["abs_diff"] == 2.0


def test_v2_refuses_a_subset_even_if_the_score_would_pass():
    r = v2_report(89.0, 100)
    assert r["pass"] is False
    assert "subset" in r["reason"] or "12,146" in r["reason"] or "12146" in r["reason"]
    # The official wrapper also refuses a short trajectory array without calling the scorer's success path.
    called = {"n": 0}

    def scorer(traj):
        called["n"] += 1
        return {"overall_pdms": 89.0, "n_scenes": traj.shape[0]}

    r2 = run_v2(_traj(100), scorer)
    assert r2["pass"] is False
    assert called["n"] == 0


def test_run_v2_uses_injected_scorer_on_full_navtest_count():
    traj = _traj(V2_N_SCENES, seed=4)

    def scorer(t):
        assert t.shape[0] == V2_N_SCENES
        return {"overall_pdms": 88.7, "n_scenes": t.shape[0],
                "components": {"NC": 1.0, "DAC": 1.0, "EP": 0.8, "TTC": 1.0, "C": 1.0}}

    r = run_v2(traj, scorer)
    assert r["pass"] is True
    assert r["overall_pdms"] == pytest.approx(88.7)
    assert r["components"]["EP"] == 0.8
