#!/usr/bin/env python3
"""Navtest primary-subset labels from OpenScene *metadata only* (pre-registration section 6).

Usage:
  python tools/build_navtest_labels.py --meta-dir <.../meta_datas/test> --filter-yaml <navtest.yaml> \
      --out-csv <private path>.csv --out-counts out_meta/navtest_subset_counts.json

The per-scene CSV is a working file (it lists tokens); only the counts JSON is committed.
"""
import argparse, json, csv, sys
from pathlib import Path
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ic041.scene_meta import iter_scenes
from ic041 import subsets as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-dir", required=True)
    ap.add_argument("--filter-yaml", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-counts", required=True)
    ap.add_argument("--sweep", action="store_true", help="also report counts for alternative thresholds")
    a = ap.parse_args()
    flt = yaml.safe_load(open(a.filter_yaml))
    recs = list(iter_scenes(Path(a.meta_dir), flt["log_names"], flt["tokens"]))
    want = set(flt["tokens"])
    got = {r["token"] for r in recs}
    fut = np.stack([r["future"] for r in recs])
    lab = S.label_scenes(fut)
    k = S.kinematics(fut)
    with open(a.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["token", "log_name", "map_location", "label", "x4s", "y4s", "psi4s_deg", "driving_command"])
        for r, l, x, y, p in zip(recs, lab, k["x"], k["y"], k["psi_deg"]):
            w.writerow([r["token"], r["log_name"], r["map_location"], l, f"{x:.3f}", f"{y:.3f}", f"{p:.2f}",
                        "".join(map(str, r["driving_command"].tolist()))])
    counts = {
        "thresholds": {"turn_psi_deg": S.TURN_PSI_DEG, "lcm_psi_deg": S.LCM_PSI_DEG, "lcm_y_m": S.LCM_Y_M, "lcm_x_m": S.LCM_X_M},
        "n_filter_tokens": len(want),
        "n_scenes_found": len(got),
        "n_missing_tokens": len(want - got),
        "n_logs": len({r["log_name"] for r in recs}),
        "n_map_locations": len({r["map_location"] for r in recs}),
        "map_locations": sorted({r["map_location"] for r in recs}),
        "TURN": int((lab == "TURN").sum()),
        "LCM": int((lab == "LCM").sum()),
        "OTHER": int((lab == "OTHER").sum()),
        "primary_subset": int((lab != "OTHER").sum()),
    }
    cmd = np.stack([r["driving_command"] for r in recs])
    names = ["right", "straight", "left", "unknown"]  # NAVSIM driving-command one-hot order: left, straight, right, unknown
    names = ["left", "straight", "right", "unknown"]
    counts["driving_command_counts_all"] = {n: int(cmd[:, i].sum()) for i, n in enumerate(names)}
    counts["driving_command_counts_primary"] = {n: int(cmd[lab != "OTHER", i].sum()) for i, n in enumerate(names)}
    counts["TURN_by_command"] = {n: int(cmd[lab == "TURN", i].sum()) for i, n in enumerate(names)}
    counts["LCM_by_command"] = {n: int(cmd[lab == "LCM", i].sum()) for i, n in enumerate(names)}
    if a.sweep:
        sw = {}
        for tp in (20, 25, 30, 45):
            for lp, ly, lx in ((5, 2.0, 15), (5, 1.5, 15), (5, 2.5, 15), (3, 2.0, 15), (8, 2.0, 15), (5, 2.0, 10), (5, 2.0, 20)):
                l2 = S.label_scenes(fut, tp, lp, ly, lx)
                sw[f"turn>={tp};lcm psi<{lp},y>={ly},x>={lx}"] = {"TURN": int((l2 == "TURN").sum()), "LCM": int((l2 == "LCM").sum())}
        counts["threshold_sweep_counts_only"] = sw
    json.dump(counts, open(a.out_counts, "w"), indent=1)
    print(json.dumps({k_: v for k_, v in counts.items() if k_ != "threshold_sweep_counts_only"}, indent=1))


if __name__ == "__main__":
    main()
