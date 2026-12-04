"""Scoring-side analysis exactly as in the pre-registration (sections 6-10). Works on per-scene PDMS tables.

Input convention: ``scores[arm][seed]`` is a float array (n_scenes,) of per-scene PDMS (0-100) over the *same*
ordered navtest scenes for every arm and seed; ``labels`` is an array of 'TURN'/'LCM'/'OTHER' of that length.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

Scores = Mapping[str, Mapping[int, np.ndarray]]


def subset_mask(labels: np.ndarray, which: str = "primary") -> np.ndarray:
    labels = np.asarray(labels)
    if which == "primary":
        return labels != "OTHER"
    if which == "all":
        return np.ones(len(labels), dtype=bool)
    return labels == which


def seed_means(scores: Scores, arm: str, mask: np.ndarray) -> np.ndarray:
    """Mean PDMS over the masked scenes, one value per seed (sorted by seed)."""
    return np.array([np.asarray(scores[arm][s])[mask].mean() for s in sorted(scores[arm])])


def mean_sd(x: np.ndarray):
    """Mean and sample SD (n - 1) over seeds; SD is NaN for a single seed."""
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else float("nan")


def a1best(scores: Scores, mask: np.ndarray) -> str:
    """The better of A1 and A1b on the primary metric (seed mean on the primary subset)."""
    cands = [a for a in ("A1", "A1b") if a in scores]
    return max(cands, key=lambda a: seed_means(scores, a, mask).mean())


def decide(scores: Scores, labels: np.ndarray, validity: Optional[Mapping[str, Optional[bool]]] = None) -> Dict:
    """Pre-registered rule (section 10).

    validity: {'V0': True/False/None, ...}; False -> INVALID (section 8: failure means INVALID, not KILL);
    None (cannot be completed) -> INCONCLUSIVE unless the rule already returned KILL.
    """
    prim = subset_mask(labels, "primary")
    allm = subset_mask(labels, "all")
    best = a1best(scores, prim)
    m2, s2 = mean_sd(seed_means(scores, "A2", prim))
    mb, sb = mean_sd(seed_means(scores, best, prim))
    m4, s4 = mean_sd(seed_means(scores, "A4", prim))
    o2, _ = mean_sd(seed_means(scores, "A2", allm))
    o0, _ = mean_sd(seed_means(scores, "A0", allm))
    G = m2 - mb
    s_star = max(s2, sb)
    kill = G < 2 * s_star
    attribution = (m2 - m4) >= 2 * max(s2, s4)
    no_regression = o2 >= o0 - 0.5
    out = {
        "A1best": best, "G": G, "s_star": s_star, "m_A2": m2, "s_A2": s2, "m_A1best": mb, "s_A1best": sb,
        "m_A4": m4, "s_A4": s4, "A2_minus_A4": m2 - m4, "overall_A2": o2, "overall_A0": o0,
        "kill_condition": bool(kill), "attribution_condition": bool(attribution), "no_regression_condition": bool(no_regression),
    }
    validity = dict(validity or {})
    if any(v is False for v in validity.values()):
        verdict = "INVALID"
    elif kill:
        verdict = "KILL"
    elif attribution and no_regression and not any(v is None for v in validity.values()):
        verdict = "GO"
    else:
        verdict = "INCONCLUSIVE"
    out["verdict"] = verdict
    return out


A5_NOT_RUN_NOTE = (
    "A5 (planner-only multi-camera upper bound) was not trained. "
    "The section 10 KILL / GO / INCONCLUSIVE rule uses A0, A1/A1b, A2 and A4 only; "
    "it does not use A5. Predicted effect P4 (subset PDMS, A5 − A2 ≥ +0.5) is not evaluated."
)


def annotate_a3_status(decision: Dict, scores: Scores, expected_seeds: Sequence[int] = (0, 1, 2)) -> Dict:
    """Record A3 seed coverage. A3 is not part of the section 10 verdict.

    A partial A3 (some but not all pre-registered seeds) is used for P5 and marked provisional.
    """
    decision = dict(decision)
    scored = sorted(int(s) for s in scores.get("A3", {}))
    expected = [int(s) for s in expected_seeds]
    decision["A3_seeds_scored"] = scored
    decision["A3_n_seeds"] = len(scored)
    decision["A3_seeds_expected"] = expected
    if not scored:
        decision["A3_status"] = "not_scored"
        decision["P5_provisional"] = False
        decision["A3_note"] = (
            "A3 was not scored. Predicted effect P5 (|A3 − A2| ≤ 0.5 on the primary subset) "
            "is not evaluated. The section 10 rule does not use A3."
        )
    elif len(scored) < len(expected):
        decision["A3_status"] = "partial"
        decision["P5_provisional"] = True
        decision["A3_note"] = (
            f"A3 is seed-{','.join(str(s) for s in scored)} only "
            f"(n={len(scored)} of {len(expected)} pre-registered seeds). "
            "P5 is provisional pending the remaining A3 seeds. "
            "The section 10 rule does not use A3."
        )
    else:
        decision["A3_status"] = "complete"
        decision["P5_provisional"] = False
    return decision


def annotate_a5_status(decision: Dict, scores: Scores) -> Dict:
    """Record whether the upper-bound arm was scored. The section 10 verdict is unchanged."""
    decision = dict(decision)
    ran = "A5" in scores and len(scores["A5"]) > 0
    decision["A5_run"] = bool(ran)
    if ran:
        decision["A5_status"] = "run"
    else:
        decision["A5_status"] = "not_run"
        decision["A5_note"] = A5_NOT_RUN_NOTE
    return decision


def paired_bootstrap_G(scores: Scores, labels: np.ndarray, n_boot: int = 10_000, seed: int = 0, best: Optional[str] = None):
    """Scene-level paired bootstrap 95% CI of G = m(A2) - m(A1best), seeds averaged (reported, not part of the rule)."""
    prim = subset_mask(labels, "primary")
    best = best or a1best(scores, prim)
    d = (np.mean([np.asarray(scores["A2"][s])[prim] for s in scores["A2"]], axis=0)
         - np.mean([np.asarray(scores[best][s])[prim] for s in scores[best]], axis=0))
    rng = np.random.default_rng(seed)
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    return {"G_point": float(d.mean()), "ci95": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))), "n_scenes": int(n)}


def nearest_train_distance(test_xy: np.ndarray, test_map: Sequence[str], train_xy: np.ndarray, train_map: Sequence[str]) -> np.ndarray:
    """Distance (m) from each test ego position to the nearest training ego position on the same map (global coords).
    Maps absent from the training set get +inf."""
    from scipy.spatial import cKDTree
    test_map = np.asarray(test_map); train_map = np.asarray(train_map)
    out = np.full(len(test_xy), np.inf)
    for m in np.unique(test_map):
        ti = np.flatnonzero(test_map == m)
        tr = np.flatnonzero(train_map == m)
        if len(tr):
            out[ti] = cKDTree(train_xy[tr]).query(test_xy[ti])[0]
    return out


def stratified_report(scores: Scores, labels: np.ndarray, dist: np.ndarray, near_m: float = 10.0) -> Dict:
    """Section 7: primary-subset arm means and A2 - A1best / A2 - A4 differences in near (< 10 m) and far strata,
    with seed SD of the difference. Also returns the reading-rule flag."""
    prim = subset_mask(labels, "primary")
    best = a1best(scores, prim)
    res: Dict = {"A1best": best}
    for name, st in (("near", dist < near_m), ("far", dist >= near_m)):
        m = prim & st
        if m.sum() == 0:
            res[name] = {"n": 0}
            continue
        per_seed = lambda arm: seed_means(scores, arm, m)
        a2, ab, a4 = per_seed("A2"), per_seed(best), per_seed("A4")
        res[name] = {
            "n": int(m.sum()),
            "A2": mean_sd(a2), best: mean_sd(ab), "A4": mean_sd(a4),
            "G": float(a2.mean() - ab.mean()),
            "A2_minus_A4": float(a2.mean() - a4.mean()),
            "s_star": max(mean_sd(a2)[1], mean_sd(ab)[1]),
        }
    res["gain_not_shown_to_survive_far"] = bool(
        res["near"].get("n", 0) + res["far"].get("n", 0) > 0
        and "G" in res["far"]
        and (decide_gain_overall(scores, labels) >= 2 * max(mean_sd(seed_means(scores, "A2", prim))[1], mean_sd(seed_means(scores, best, prim))[1]))
        and res["far"]["G"] < 1 * res["far"]["s_star"]
    )
    if "G" in res.get("near", {}) and "G" in res.get("far", {}):
        res["P6_far_ge_half_near"] = bool(res["far"]["G"] >= 0.5 * res["near"]["G"])
    return res


def decide_gain_overall(scores: Scores, labels: np.ndarray) -> float:
    prim = subset_mask(labels, "primary")
    best = a1best(scores, prim)
    return float(seed_means(scores, "A2", prim).mean() - seed_means(scores, best, prim).mean())


def predicted_effects(scores: Scores, labels: np.ndarray, dist: Optional[np.ndarray] = None) -> Dict[str, Optional[bool]]:
    """Check the numbers of section 9 (P1-P6) against results. Returns pass/fail per prediction."""
    prim = subset_mask(labels, "primary"); allm = subset_mask(labels, "all")
    best = a1best(scores, prim)
    mean = lambda arm, m: float(seed_means(scores, arm, m).mean())
    out: Dict[str, Optional[bool]] = {}
    p1 = mean("A2", allm) - mean(best, allm)
    out["P1_overall_A2_minus_best_in_[0,0.8]"] = bool(0.0 <= p1 <= 0.8)
    p2 = mean("A2", prim) - mean(best, prim)
    out["P2_subset_A2_minus_best_in_[0.3,2.5]"] = bool(0.3 <= p2 <= 2.5)
    out["P3_subset_A2_minus_A4_ge_0.5"] = bool(mean("A2", prim) - mean("A4", prim) >= 0.5)
    out["P4_subset_A5_minus_A2_ge_0.5"] = bool(mean("A5", prim) - mean("A2", prim) >= 0.5) if "A5" in scores else None
    out["P5_abs_A3_minus_A2_le_0.5"] = bool(abs(mean("A3", prim) - mean("A2", prim)) <= 0.5) if "A3" in scores else None
    if dist is not None:
        r = stratified_report(scores, labels, dist)
        out["P6_far_gain_ge_half_near_gain"] = r.get("P6_far_ge_half_near")
    else:
        out["P6_far_gain_ge_half_near_gain"] = None
    return out
