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


def test_window_matching_criteria():
    from ic041.stepchecks import window_matching_report as W
    logs = [f"l{i}" for i in range(10)]
    need = {l: True for l in logs}
    ok = W(logs, logs, logs, need, 90, 100, {l: (9, 10) for l in logs})
    assert ok["pass"] and ok["log_overlap_fraction"] == 1.0 and ok["per_log_complete_fraction"]["min"] == 0.9
    # 8/10 logs in a history archive: P1 fails; a log that needs no history-only frame is matched without one
    r = W(logs, logs, logs[:8], need, 90, 100)
    assert not r["criteria"]["P1_window_logs_matched_ge_0.90"] and r["criteria"]["P2_complete_scenes_ge_0.5_of_candidates"] and r["window_logs_matched"] == 8
    r = W(logs, logs, logs[:8], {**need, "l8": False, "l9": False}, 90, 100)
    assert r["criteria"]["P1_window_logs_matched_ge_0.90"] and r["window_logs_history_not_needed"] == 2
    # 90% boundary is inclusive (9/10), a window log missing from every current archive is unmatched
    assert W(logs, logs[:9], logs, need, 90, 100)["criteria"]["P1_window_logs_matched_ge_0.90"]
    assert not W(logs, logs[:8], logs, need, 90, 100)["criteria"]["P1_window_logs_matched_ge_0.90"]
    # P2: 49/100 fails, 50/100 passes (threshold 0.5 unchanged)
    assert not W(logs, logs, logs, need, 49, 100)["criteria"]["P2_complete_scenes_ge_0.5_of_candidates"]
    assert W(logs, logs, logs, need, 50, 100)["criteria"]["P2_complete_scenes_ge_0.5_of_candidates"]


def test_pick_consecutive_clips():
    frames = [{"cams": {c: {"data_path": f"l/{c}/{i}.jpg"} for c in ("CAM_F0", "CAM_L0", "CAM_R0")}} for i in range(6)]
    avail = {f["cams"][c]["data_path"] for f in frames for c in f["cams"] if f is not frames[3]}
    assert pick_consecutive_clips(frames, avail) == [(0, 1), (1, 2), (4, 5)]


def test_env_report_smoke(tmp_path):
    r = env_report(disk_paths=(str(tmp_path),), check_internet=False, session_seconds=3600)
    assert r["session_seconds_budget"] == 3600 and r["disk"][str(tmp_path)]["free_gb"] > 0
    assert "cuda_available" in r["gpu"] and "mem_total_gb" in r["memory"] and "internet" not in r
