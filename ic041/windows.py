"""Log windows and the archives that can hold their frames (pure functions; no network).

Layout of the HF navtrain camera archives (``evidence/hf_navsim_first_logs.json``, ``evidence/hf_navsim_tree.json``):
per type (current / history) the 32 archives form 4 runs of 8 consecutive archives (1-8, 9-16, 17-24, 25-32); inside a run
the archives are consecutive slices of one ASCII-sorted list of log names, and every log is in exactly one run per type.
The run of a log in ``current`` need not be the run of that log in ``history``, so ``current_n`` and ``history_n`` are not
log-aligned.  A log whose name lies between the first logs of two consecutive archives of a run is therefore in one of
(up to) 4 current archives and 4 history archives, one per run; a log equal to the first log of an archive may also have
started in the previous archive of that run (byte-split), so the previous archive is counted as a candidate too.

A *window* is a block of consecutive logs of the sorted navtrain log list (rank range).  Every archive that can hold a log of
the window is streamed once (``candidate_pieces``); a scene of the window is used only if all six frames were found.
"""
from __future__ import annotations

import itertools
import json
from typing import Dict, List, Sequence, Tuple

PER_RUN = 8
RUNS = 4


def load_layout(first_logs_json: str, tree_json: str, per_run: int = PER_RUN, n_expected: int = 64) -> List[Dict]:
    """[{kind, n, run, idx, last_in_run, first_log, size, sha256, name}] for the archives (64 on the HF dataset)."""
    fl = json.load(open(first_logs_json))["archives"]
    tree = {x["path"].split("/")[-1]: x for x in json.load(open(tree_json)) if x.get("type", "file") == "file"}
    pieces = []
    for a in fl:
        if a.get("source") != "hf":
            continue
        name = a["file"]
        kind, n = name[len("navtrain_"):-len(".tgz")].split("_")
        n = int(n)
        pieces.append({"kind": kind, "n": n, "run": (n - 1) // per_run, "idx": (n - 1) % per_run, "last_in_run": (n - 1) % per_run == per_run - 1, "first_log": a["first_log"],
                       "size": int(tree[name]["size"]), "sha256": (tree[name].get("lfs") or {}).get("oid"), "name": name})
    assert len(pieces) == n_expected, len(pieces)
    return sorted(pieces, key=lambda p: (p["kind"], p["n"]))


def candidate_pieces(layout: Sequence[Dict], first_log: str, last_log: str) -> List[Dict]:
    """Archives that can contain a log ``first_log <= log <= last_log`` (ASCII order). The upper bound of the last archive of
    a run is open (no later archive to bound it)."""
    by = {(p["kind"], p["n"]): p for p in layout}
    out = []
    for p in layout:
        nxt = None if p["last_in_run"] else by.get((p["kind"], p["n"] + 1))
        lo_ok = nxt is None or first_log <= nxt["first_log"]       # window starts before the next archive's first log (inclusive)
        hi_ok = last_log >= p["first_log"]                          # window ends at or after this archive's first log
        # a log equal to the next archive's first log may have started in this archive: counted by lo_ok (<=)
        if lo_ok and hi_ok:
            out.append(p)
    return out


def next_first_log(layout: Sequence[Dict], p: Dict):
    """First log of the next archive of the same run (None for the last archive of a run)."""
    if p["last_in_run"]:
        return None
    for q in layout:
        if q["kind"] == p["kind"] and q["n"] == p["n"] + 1:
            return q["first_log"]
    return None


def window_logs(sorted_logs: Sequence[str], windows: Sequence[Tuple[int, int]]) -> List[str]:
    """Log names of rank windows ``[a, b)`` of the sorted navtrain log list."""
    out = []
    for a, b in windows:
        out += list(sorted_logs[a:b])
    return out


def pieces_for_windows(layout, sorted_logs, windows):
    seen = {}
    for a, b in windows:
        for p in candidate_pieces(layout, sorted_logs[a], sorted_logs[b - 1]):
            seen[(p["kind"], p["n"])] = p
    return [seen[k] for k in sorted(seen, key=lambda k: (k[0], k[1]))]


def plan_cost(layout, sorted_logs, windows):
    ps = pieces_for_windows(layout, sorted_logs, windows)
    return sum(p["size"] for p in ps), ps


def search_windows(layout, sorted_logs, k: int = 3, width: int = 97, step: int = 1):
    """Placement rule (fixed before any frame is read): k windows of ``width`` consecutive logs, window i starting inside
    the i-th k-th of the sorted log list (so the windows are spread over the date-sorted list); among all placements
    (start stride ``step``) choose the one with the fewest archive bytes; ties -> earliest starts. Depends only on log names
    and archive first logs / sizes."""
    n = len(sorted_logs)
    seg = n // k
    ranges = [range(i * seg, (i + 1) * seg - width + 1, step) for i in range(k)]
    best = None
    for starts in itertools.product(*ranges):
        ws = [(s, s + width) for s in starts]
        c, _ = plan_cost(layout, sorted_logs, ws)
        if best is None or c < best[0]:
            best = (c, ws)
    return best
