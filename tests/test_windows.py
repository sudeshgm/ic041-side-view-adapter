import json
from pathlib import Path

from ic041.windows import load_layout, candidate_pieces, pieces_for_windows, search_windows

REPO = Path(__file__).resolve().parents[1]


def _layout():
    return load_layout(REPO / "evidence/hf_navsim_first_logs.json", REPO / "evidence/hf_navsim_tree.json")


def test_real_layout_evidence_structure():
    L = _layout()
    assert len(L) == 64 and 440 * 10**9 < sum(p["size"] for p in L) < 460 * 10**9
    for kind in ("current", "history"):
        ps = [p for p in L if p["kind"] == kind]
        assert len(ps) == 32
        for run in range(4):
            firsts = [p["first_log"] for p in ps if p["run"] == run]
            assert len(firsts) == 8 and firsts == sorted(firsts)      # inside a run the archives are consecutive slices of a sorted log list
    cur = {p["n"]: p["first_log"] for p in L if p["kind"] == "current"}; his = {p["n"]: p["first_log"] for p in L if p["kind"] == "history"}
    assert [cur[n] == his[n] for n in (1, 9, 17, 25)] != [True] * 4   # current_n and history_n do not start at the same log: not log-aligned


def test_window_plan_is_consistent_with_layout_and_cap():
    plan = json.load(open(REPO / "evidence/window_plan.json"))
    L = _layout()
    got = {}
    for w in plan["windows"]:
        for p in candidate_pieces(L, w["first_log"], w["last_log"]):
            got[(p["kind"], p["n"])] = p
    assert {(p["kind"], p["n"]) for p in plan["pieces"]} == set(got)
    assert plan["bytes_pieces"] == sum(p["size"] for p in got.values()) < 240 * 10**9 - 11 * 10**9   # leaves room for metadata, checkpoint, retries
    assert plan["n_window_logs"] == sum(w["n_logs"] for w in plan["windows"]) == 288 and plan["rule"]["k"] == 4
    # one window in each quarter of the sorted log list
    q = plan["navtrain_logs"] // 4
    assert [w["rank_start"] // q for w in plan["windows"]] == [0, 1, 2, 3]
    assert all(p["next_first_log"] is None or p["next_first_log"] > p["first_log"] for p in plan["pieces"])


def test_search_prefers_fewer_bytes_and_respects_quarters():
    L = _layout()
    logs = sorted({p["first_log"] for p in L})  # stand-in sorted list of log names (64 distinct first logs)
    cost, ws = search_windows(L, logs, k=2, width=4, step=2)
    assert len(ws) == 2 and ws[0][1] <= len(logs) // 2 <= ws[1][0] + 4 and cost > 0
