#!/usr/bin/env python3
"""Fix the log windows for job 1 (metadata + archive layout only; no frames are read).

Rule: K windows of W consecutive logs of the ASCII-sorted navtrain log list; window i starts inside the i-th K-th of the list;
among the placements on a stride-S grid the one that needs the fewest archive bytes is chosen (ties: earliest).
Writes evidence/window_plan.json, which the job reads (so the windows are fixed, not recomputed on the notebook).
  python tools/plan_windows.py --filter-yaml navtrain.yaml [--k 4 --width 72 --step 12]
"""
import argparse, hashlib, json, sys
from pathlib import Path
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from ic041.windows import load_layout, search_windows, pieces_for_windows, window_logs, next_first_log


def make_plan(layout, sorted_logs, k, width, step, windows=None):
    if windows is None:
        cost, windows = search_windows(layout, sorted_logs, k, width, step)
    windows = [tuple(w) for w in windows]
    pieces = pieces_for_windows(layout, sorted_logs, windows)
    wl = window_logs(sorted_logs, windows)
    return {
        "rule": {"k": k, "width": width, "step": step,
                 "text": "K windows of W consecutive logs of the ASCII-sorted navtrain log list; window i starts inside the i-th K-th of the list; "
                         "placement with the fewest archive bytes on a stride-S grid (earliest on ties); chosen from log names and archive "
                         "first logs / sizes only, before any frame or feature is read"},
        "navtrain_logs": len(sorted_logs), "navtrain_logs_sha256": hashlib.sha256("\n".join(sorted_logs).encode()).hexdigest(),
        "windows": [{"rank_start": a, "rank_end": b, "first_log": sorted_logs[a], "last_log": sorted_logs[b - 1], "n_logs": b - a} for a, b in windows],
        "n_window_logs": len(wl),
        "pieces": [{"kind": p["kind"], "n": p["n"], "size": p["size"], "first_log": p["first_log"], "next_first_log": next_first_log(layout, p), "sha256_lfs": p["sha256"]} for p in pieces],
        "n_pieces": len(pieces), "bytes_pieces": sum(p["size"] for p in pieces),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter-yaml", required=True); ap.add_argument("--k", type=int, default=4); ap.add_argument("--width", type=int, default=72)
    ap.add_argument("--step", type=int, default=12); ap.add_argument("--out", default=str(REPO / "evidence/window_plan.json"))
    a = ap.parse_args()
    logs = sorted(yaml.safe_load(open(a.filter_yaml))["log_names"])
    layout = load_layout(REPO / "evidence/hf_navsim_first_logs.json", REPO / "evidence/hf_navsim_tree.json")
    plan = make_plan(layout, logs, a.k, a.width, a.step)
    json.dump(plan, open(a.out, "w"), indent=1)
    print(json.dumps({k: plan[k] for k in ("windows", "n_window_logs", "n_pieces", "bytes_pieces")}, indent=1))


if __name__ == "__main__":
    main()
