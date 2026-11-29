"""Pure-function parts of the job-1 Step 0 checks and the pairing measurement, with explicit pass/fail criteria.

Criteria are fixed here, before any real token has been seen.

[VERIFY] side crops (pre-registration section 2, V3) passes iff ALL hold on >= 6 scenes (target 8):
  S1  every token of F0, L0, R0 is finite (finite fraction == 1.0);
  S2  for each side view, the median over the 256 channels of SD_side / SD_front lies in [0.1, 10]
      (SD of a channel = standard deviation over all tokens of all scenes);
  S3  for each side view, at least 90% of channels have SD_side / SD_front in [0.1, 10];
  S4  the mean over scenes of cos(mean token of L0, mean token of R0) is < 0.99;
  S5  per-scene token means of each side view are not constant across scenes: the median over channels of the SD across
      scenes of the scene-mean exceeds 1e-3 times the median per-channel token SD of the same view.

[VERIFY] frame matching (job 1 v3; the archives are not log-aligned, so the criteria apply to the logs of the windows and to
frames matched ACROSS archives).  Evaluated once every candidate archive of the windows has been streamed and verified.
  P1  at least 0.90 of the window logs are matched: seen in some current archive AND (seen in some history archive OR the
      log needs no history-only frame -- metadata: every previous frame of its scenes is also a current frame of the log);
  P2  the number of complete scenes (all six frames found, wherever they were stored) >= 0.5 * (number of navtrain-filter
      scenes in the window logs).
Thresholds 0.90 and 0.50 are those of the earlier per-pair form.  Reinterpretation: the earlier P1 compared the logs of one
current archive with the logs of the history archive of the same index (|L & H| / |L|); with unaligned archives the unit is
the window log and "both" means any current archive and any history archive that can hold it.  The earlier P2 denominator
(scenes of logs seen in both archives of a pair) is now the scenes of the window logs.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SIDE_SD_RATIO_RANGE = (0.1, 10.0)
MIN_SCENES = 6
COS_MAX = 0.99
CHANNEL_FRACTION_MIN = 0.90
SCENE_VARIATION_MIN = 1e-3
PAIR_LOG_OVERLAP_MIN = 0.90
PAIR_COMPLETE_MIN = 0.50


def token_stats(tokens: np.ndarray) -> Dict:
    """tokens: (N scenes, 3 views [F0, L0, R0], 128, C). Statistics and the S1-S5 pass/fail evaluation."""
    t = np.asarray(tokens, dtype=np.float32)
    n, v, k, c = t.shape
    assert v == 3
    out: Dict = {"n_scenes": int(n), "channels": int(c)}
    out["finite_fraction"] = {name: float(np.isfinite(t[:, i]).mean()) for i, name in enumerate(("F0", "L0", "R0"))}
    tt = np.where(np.isfinite(t), t, 0.0)
    sd = {name: tt[:, i].reshape(-1, c).std(axis=0) for i, name in enumerate(("F0", "L0", "R0"))}
    mean = {name: tt[:, i].reshape(-1, c).mean(axis=0) for i, name in enumerate(("F0", "L0", "R0"))}
    out["mean_over_all"] = {k_: float(m.mean()) for k_, m in mean.items()}
    out["median_channel_sd"] = {k_: float(np.median(s)) for k_, s in sd.items()}
    lo, hi = SIDE_SD_RATIO_RANGE
    for side in ("L0", "R0"):
        ratio = sd[side] / np.maximum(sd["F0"], 1e-12)
        out[f"sd_ratio_{side}_over_F0_median"] = float(np.median(ratio))
        out[f"sd_ratio_{side}_over_F0_frac_in_range"] = float(np.mean((ratio >= lo) & (ratio <= hi)))
        scene_mean = tt[:, 1 if side == "L0" else 2].mean(axis=1)  # (N, C)
        out[f"scene_variation_{side}"] = float(np.median(scene_mean.std(axis=0)) / max(float(np.median(sd[side])), 1e-12))
    sm = tt.mean(axis=2)  # (N, 3, C) per-scene mean token per view
    def cos(a, b):
        return float(np.sum(a * b, -1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)) if a.ndim == 1 else \
            np.sum(a * b, -1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
    out["cos_L0_R0_mean_over_scenes"] = float(np.mean(cos(sm[:, 1], sm[:, 2])))
    out["cos_F0_L0_mean_over_scenes"] = float(np.mean(cos(sm[:, 0], sm[:, 1])))
    out["cos_F0_R0_mean_over_scenes"] = float(np.mean(cos(sm[:, 0], sm[:, 2])))
    crit = {
        "S0_enough_scenes": bool(n >= MIN_SCENES),
        "S1_all_finite": bool(all(f == 1.0 for f in out["finite_fraction"].values())),
        "S2_median_sd_ratio_in_range": bool(all(lo <= out[f"sd_ratio_{s}_over_F0_median"] <= hi for s in ("L0", "R0"))),
        "S3_90pct_channels_in_range": bool(all(out[f"sd_ratio_{s}_over_F0_frac_in_range"] >= CHANNEL_FRACTION_MIN for s in ("L0", "R0"))),
        "S4_cos_L0_R0_below_0.99": bool(out["cos_L0_R0_mean_over_scenes"] < COS_MAX),
        "S5_scene_variation": bool(all(out[f"scene_variation_{s}"] > SCENE_VARIATION_MIN for s in ("L0", "R0"))),
    }
    out["criteria"] = crit
    out["pass"] = bool(all(crit.values()))
    return out


def pick_consecutive_clips(frames: Sequence[dict], available: set, max_scenes: int = 8) -> List[Tuple[int, int]]:
    """From one log's ordered frame dicts and a set of metadata image paths present in the downloaded archive heads,
    return (prev_index, cur_index) pairs of consecutive frames whose F0/L0/R0 images are all available."""
    def ok(i):
        return all(frames[i]["cams"][c]["data_path"] in available for c in ("CAM_F0", "CAM_L0", "CAM_R0"))
    return [(i - 1, i) for i in range(1, len(frames)) if ok(i - 1) and ok(i)][:max_scenes]


def pairing_report(logs_current: Sequence[str], logs_history: Sequence[str], n_complete: int, n_filter_scenes_in_common: int) -> Dict:
    L, H = set(logs_current), set(logs_history)
    both = L & H
    overlap = len(both) / max(len(L), 1)
    complete_frac = n_complete / max(n_filter_scenes_in_common, 1)
    crit = {"P1_log_overlap_ge_0.90": bool(overlap >= PAIR_LOG_OVERLAP_MIN),
            "P2_complete_scenes_ge_0.5_of_candidates": bool(complete_frac >= PAIR_COMPLETE_MIN)}
    return {"logs_current": len(L), "logs_history": len(H), "logs_both": len(both), "log_overlap_fraction": overlap,
            "n_complete_scenes": int(n_complete), "n_filter_scenes_in_common_logs": int(n_filter_scenes_in_common),
            "complete_fraction": complete_frac, "criteria": crit, "pass": bool(all(crit.values()))}


def window_matching_report(window_logs: Sequence[str], logs_in_current: Sequence[str], logs_in_history: Sequence[str],
                           history_needed: Dict[str, bool], n_complete: int, n_candidate_scenes: int,
                           complete_per_log: Optional[Dict[str, Tuple[int, int]]] = None) -> Dict:
    """P1 / P2 for the window logs (see module docstring). ``logs_in_*``: every log seen in any streamed archive of that type.
    ``complete_per_log``: {log: (complete scenes, candidate scenes)} for diagnostics only."""
    W, C, H = list(window_logs), set(logs_in_current), set(logs_in_history)
    matched = [l for l in W if l in C and (l in H or not history_needed.get(l, True))]
    p1 = len(matched) / max(len(W), 1)
    p2 = n_complete / max(n_candidate_scenes, 1)
    crit = {"P1_window_logs_matched_ge_0.90": bool(p1 >= PAIR_LOG_OVERLAP_MIN),
            "P2_complete_scenes_ge_0.5_of_candidates": bool(p2 >= PAIR_COMPLETE_MIN)}
    rep = {"window_logs": len(W), "window_logs_seen_in_current": sum(l in C for l in W), "window_logs_seen_in_history": sum(l in H for l in W),
           "window_logs_history_not_needed": sum(not history_needed.get(l, True) for l in W), "window_logs_matched": len(matched),
           "log_overlap_fraction": p1, "n_complete_scenes": int(n_complete), "n_candidate_scenes_in_window_logs": int(n_candidate_scenes),
           "complete_fraction": p2, "unmatched_logs_first_20": [l for l in W if l not in set(matched)][:20],
           "criteria": crit, "pass": bool(all(crit.values()))}
    if complete_per_log:
        fr = sorted(c / max(n, 1) for c, n in complete_per_log.values())
        rep["per_log_complete_fraction"] = {"min": fr[0], "median": fr[len(fr) // 2], "logs_with_zero_complete": sum(1 for c, _ in complete_per_log.values() if c == 0)}
    return rep


def navtest_completeness_report(expected_logs: Sequence[str], seen_logs: Sequence[str], n_complete: int,
                                n_candidate_scenes: int, complete_per_log: Optional[Dict[str, Tuple[int, int]]] = None) -> Dict:
    """Completeness of the full navtest filter (frozen pre-registration §5: every navtest scene, no change to the eval set).

    N1: every navtest-filter log is seen in some verified archive.
    N2: every navtest-filter scene is complete (all six frames of F0, L0, R0 at t and t−1 found).
    Both must hold; a shortfall is a failed check, not a reason to drop scenes from the eval set.
    """
    W, S = list(expected_logs), set(seen_logs)
    n_matched = sum(1 for l in W if l in S)
    p1 = n_matched / max(len(W), 1)
    p2 = n_complete / max(n_candidate_scenes, 1)
    crit = {"N1_all_navtest_logs_seen": bool(n_matched == len(W) and len(W) > 0),
            "N2_all_navtest_scenes_complete": bool(n_complete == n_candidate_scenes and n_candidate_scenes > 0)}
    rep = {"navtest_logs": len(W), "navtest_logs_seen": n_matched, "log_fraction": p1,
           "n_complete_scenes": int(n_complete), "n_candidate_scenes": int(n_candidate_scenes),
           "complete_fraction": p2, "missing_logs_first_20": [l for l in W if l not in S][:20],
           "criteria": crit, "pass": bool(all(crit.values()))}
    if complete_per_log:
        fr = sorted(c / max(n, 1) for c, n in complete_per_log.values())
        rep["per_log_complete_fraction"] = {"min": fr[0] if fr else 0.0, "median": fr[len(fr) // 2] if fr else 0.0,
                                            "logs_with_zero_complete": sum(1 for c, _ in complete_per_log.values() if c == 0)}
    return rep
