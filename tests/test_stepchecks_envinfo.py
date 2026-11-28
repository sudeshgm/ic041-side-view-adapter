import numpy as np
from ic041.stepchecks import token_stats, pairing_report, pick_consecutive_clips
from ic041.envinfo import env_report


def _tok(n=8, scale_side=1.0, same=False, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.standard_normal((n, 3, 128, 256)).astype(np.float32)
    t += rng.standard_normal((n, 3, 1, 256)).astype(np.float32) * 0.5   # scene-level variation
    t[:, 1:] *= scale_side
    if same:
        t[:, 2] = t[:, 1]
    return t


def test_token_stats_pass_and_each_criterion_can_fail():
    assert token_stats(_tok())["pass"]
    assert not token_stats(_tok(scale_side=50.0))["criteria"]["S2_median_sd_ratio_in_range"]
    assert not token_stats(_tok(scale_side=0.01))["criteria"]["S3_90pct_channels_in_range"]
    assert not token_stats(_tok(same=True))["criteria"]["S4_cos_L0_R0_below_0.99"]
    t = _tok(); t[0, 1, 0, 0] = np.nan
    assert not token_stats(t)["criteria"]["S1_all_finite"]
    assert not token_stats(_tok(n=4))["criteria"]["S0_enough_scenes"]
    const = np.repeat(_tok(n=1), 8, axis=0)   # identical scenes: no variation across scenes
    assert not token_stats(const)["criteria"]["S5_scene_variation"]


def test_pairing_criteria():
    ok = pairing_report(["a", "b", "c", "d"], ["a", "b", "c", "d", "e"], 80, 100)
    assert ok["pass"] and ok["log_overlap_fraction"] == 1.0
    assert not pairing_report(["a", "b", "c", "d"], ["a", "x"], 80, 100)["criteria"]["P1_log_overlap_ge_0.90"]
    assert not pairing_report(["a"], ["a"], 10, 100)["criteria"]["P2_complete_scenes_ge_0.5_of_candidates"]


def test_pick_consecutive_clips():
    frames = [{"cams": {c: {"data_path": f"l/{c}/{i}.jpg"} for c in ("CAM_F0", "CAM_L0", "CAM_R0")}} for i in range(6)]
    avail = {f["cams"][c]["data_path"] for f in frames for c in f["cams"] if f is not frames[3]}
    assert pick_consecutive_clips(frames, avail) == [(0, 1), (1, 2), (4, 5)]


def test_env_report_smoke(tmp_path):
    r = env_report(disk_paths=(str(tmp_path),), check_internet=False, session_seconds=3600)
    assert r["session_seconds_budget"] == 3600 and r["disk"][str(tmp_path)]["free_gb"] > 0
    assert "cuda_available" in r["gpu"] and "mem_total_gb" in r["memory"] and "internet" not in r
