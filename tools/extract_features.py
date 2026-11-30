#!/usr/bin/env python3
"""Job 1 feature extraction in ONE pass over the archives of the log windows.

``run_pass`` is what ``tools/run_job1.py`` calls. Every archive that can hold a log of the windows (``evidence/window_plan.json``)
is streamed once and verified (byte count == server size, SHA-256 == published checksum when given, curl exit code 0, tar stream
not truncated; at most ``max_attempts`` attempts per archive, then ``TruncatedStream``). Needed frames go to an on-disk store;
after each verified archive every (scene, view) whose two frames are both stored is encoded. Nothing is scored from an unverified
archive: frames of a failed attempt are rolled back. Matching P1/P2 is evaluated after all archives are done.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ic041.archive import scan
from ic041.extract import FrameStore, WindowEngine, VIEWS
from ic041.netstream import CurlError, CurlStream, head_info, verify
from ic041.stepchecks import window_matching_report

HF = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/navsim"


def curl_stream(url: str, nbytes=None, **kw):
    """Streaming download (``ic041.netstream.CurlStream``: HTTP/1.1, ``--retry-all-errors``, exit-code check in ``finish()``).
    ``nbytes``: only the first bytes (range request)."""
    return CurlStream(url, nbytes, **kw)


class TruncatedStream(RuntimeError):
    """An archive could not be streamed completely and verified within the allowed attempts (or the stream cap)."""

    def __init__(self, piece, attempts, bytes_streamed, reason="truncated_stream"):
        super().__init__(f"{piece}: {reason} after {len(attempts)} attempt(s)")
        self.pair = self.piece = piece
        self.attempts, self.bytes_streamed, self.reason = attempts, bytes_streamed, reason


def _open(url, opener, head_fn):
    rec = {"url": url}
    try:
        head = head_fn(url)
    except Exception as e:  # HEAD failed: the archive cannot be verified, so it is not used
        rec.update(curl_error=f"head: {e}", verified=False, bytes=0)
        return None, None, rec
    return head, opener(url), rec


def _close_and_verify(rec, head, stream, inv):
    """Verify the stream that ``inv`` was read from. Never leaves curl running."""
    err = None
    if inv["truncated"]:  # unreadable or ended early: no point downloading the rest
        info = stream.snapshot()
        stream.close()
    else:
        try:
            info = stream.finish(strict=True)
        except CurlError as e:
            info, err = e.info, str(e)
    rec.update(verify(info, head, inv["truncated"], err))
    rec["logs_seen"] = len(inv["logs"])
    return rec["verified"]


def piece_name(p):
    """File name of one archive. Navtrain pieces use ``kind`` and ``n``; navtest pieces set ``filename``."""
    return p.get("filename") or f"navtrain_{p['kind']}_{p['n']}.tgz"


def piece_url(p, base_url: str) -> str:
    """Absolute URL of one archive. A piece may give ``url``; otherwise ``base_url/filename``."""
    if p.get("url"):
        return p["url"]
    return f"{base_url.rstrip('/')}/{piece_name(p)}"


def stream_piece(piece, base_url, engine, store, opener, head_fn, max_attempts, retry_wait, budget_left=None,
                 retry_budget_uses_plan_size=False):
    """Stream one archive (<= max_attempts attempts). Returns (record, inventory); frames are committed only when verified.

    Before a retry, if ``budget_left`` is set, a further attempt is not started when it would exceed the remaining
    budget. The default estimate (Job 1) is the size of the failed attempt. When ``retry_budget_uses_plan_size`` is
    true (Job 2), the check is ``(bytes already read on this archive, failed attempts included) + piece["size"]``.
    """
    name, attempts, total = piece_name(piece), [], 0
    for attempt in range(1, max_attempts + 1):
        if attempt > 1:
            if budget_left is not None:
                if retry_budget_uses_plan_size:
                    if total + int(piece["size"]) > budget_left:
                        raise TruncatedStream(name, attempts, total, "stream_limit")
                elif total + attempts[-1].get("bytes", 0) > budget_left:
                    raise TruncatedStream(name, attempts, total, "stream_limit")
            time.sleep(retry_wait)
        ta = time.time()
        store.rollback()
        head, stream, rec = _open(piece_url(piece, base_url), opener, head_fn)
        rec.update(attempt=attempt, archive=name)
        attempts.append(rec)
        if stream is None:
            rec["sec"] = time.time() - ta
            continue
        try:
            inv = scan(stream, engine.needed, engine.handler)
        except BaseException:
            stream.close(); raise
        ok = _close_and_verify(rec, head, stream, inv)
        # the plan was made from the archive sizes / LFS checksums seen when the layout evidence was collected: if the server now
        # reports different ones, the layout evidence is stale and the archive is not used
        if ok and piece.get("sha256_lfs") and rec.get("expected_sha256") and piece["sha256_lfs"].lower() != str(rec["expected_sha256"]).lower():
            rec["verified"], ok, rec["plan_mismatch"] = False, False, "sha256 differs from the plan"
        if ok and piece.get("size") and rec.get("expected_size") and int(piece["size"]) != int(rec["expected_size"]):
            rec["verified"], ok, rec["plan_mismatch"] = False, False, "size differs from the plan"
        total += rec["bytes"]
        rec["sec"] = time.time() - ta
        if ok:
            rec["n_frames_staged"] = len(store._staged)
            store.commit()
            return {"archive": name, "kind": piece["kind"], "n": piece["n"], "attempts": attempts, "bytes": total, "verified": True,
                    "inventory": {k: v for k, v in inv.items() if k not in ("files_per_log", "logs", "log_order")}}, inv
        store.rollback()
    raise TruncatedStream(name, attempts, total)


def layout_diagnostics(piece, inv):
    """Does the archive look as the layout evidence says?

    Navtrain pieces record ``first_log`` / ``next_first_log`` (sorted-run slices). Navtest pieces record the official
    log list of the shard (``logs``); the check is membership, not tar order.
    """
    order = inv["log_order"]
    out = {"n_logs": len(order), "logs_ascending": order == sorted(order)}
    if "first_log" in piece:
        lo, hi = piece["first_log"], piece.get("next_first_log")
        out["first_log_as_planned"] = bool(order and order[0] == lo)
        out["n_logs_outside_expected_range"] = sum(1 for l in order if l < lo or (hi is not None and l > hi))
    if "logs" in piece:
        planned, seen = set(piece["logs"]), set(order)
        out["logs_planned"] = len(planned)
        out["logs_seen_in_plan"] = len(seen & planned)
        out["logs_unexpected"] = sorted(seen - planned)
    return out


def _plan_hash(pieces, recs):
    key = json.dumps([[p["kind"], p["n"], p["size"]] for p in pieces] + [len(recs), recs[0]["token"] if recs else "", recs[-1]["token"] if recs else ""])
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def run_pass(pieces, recs, rel, out: Path, scratch: Path, small: Path = None, base_url: str = HF, n_c1: int = 64, max_attempts: int = 3,
             retry_wait: float = 10.0, budget_bytes=None, opener=curl_stream, head_fn=head_info, should_stop=None, log=print,
             history_needed=None, shard_size: int = 1000, report: str = "windows", retry_budget_uses_plan_size=False):
    """Stream every archive of ``pieces`` once, match frames across archives, write shards of the complete scenes.
    ``recs``: scene records of the window logs. ``should_stop(piece, bytes_streamed) -> reason|None`` is asked before each archive.
    Returns (meta, c1_inputs|None); ``meta['stopped']`` is a reason string when the pass ended before all archives were done
    (no shards are written then). Raises ``TruncatedStream`` when an archive fails verification ``max_attempts`` times.
    Restarting with the same scratch folder continues after the last committed archive."""
    out.mkdir(parents=True, exist_ok=True); scratch.mkdir(parents=True, exist_ok=True)
    small = small or out
    small.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    S = len(recs)
    state_p = scratch / "pass_state.json"
    phash = _plan_hash(pieces, recs)
    state = json.load(open(state_p)) if state_p.exists() else {}
    resume = bool(state) and state.get("plan_hash") == phash and (scratch / "done.npy").exists() and (scratch / "tokens.npy").exists()
    if not resume:
        state = {"plan_hash": phash, "pieces": {}, "bytes_streamed": 0}
    store = FrameStore(str(scratch / "frames.u8"), resume=resume)
    tokens = np.lib.format.open_memmap(str(scratch / "tokens.npy"), mode="r+" if resume else "w+", dtype=np.float16, shape=(S, 3, 128, 256))
    done = np.load(scratch / "done.npy") if resume else np.zeros((S, 3), bool)
    cand = {}

    def hook(i, v, clip):
        if v == 0 and len(cand) < 3 * n_c1:
            cand[i] = clip
    engine = WindowEngine(recs, store, rel.encode, tokens, done, batch=16, clip_hook=hook)
    stopped = None
    log(f"pass: {len(pieces)} archives, {S} candidate scenes, {len(engine.needed)} frames needed, resume={resume} "
        f"({len(state['pieces'])} archives already done)")
    try:
        for k, p in enumerate(pieces):
            name = piece_name(p)
            if name in state["pieces"]:
                continue
            if should_stop is not None:
                why = should_stop(p, state["bytes_streamed"])
                if why:
                    stopped = why; break
            budget_left = None if budget_bytes is None else budget_bytes - state["bytes_streamed"]
            try:
                rec, inv = stream_piece(p, base_url, engine, store, opener, head_fn, max_attempts, retry_wait, budget_left,
                                        retry_budget_uses_plan_size=retry_budget_uses_plan_size)
            except TruncatedStream as e:
                state["bytes_streamed"] += e.bytes_streamed
                e.bytes_total_pass = state["bytes_streamed"]   # every attempt of every archive so far
                json.dump(state, open(state_p, "w"), default=str)
                raise
            rec["layout"] = layout_diagnostics(p, inv)
            rec["logs"] = inv["logs"]
            tn = time.time()
            n_enc = engine.encode_ready()
            rec["n_clips_encoded_after"] = n_enc; rec["sec_encode"] = time.time() - tn
            state["bytes_streamed"] += rec["bytes"]
            state["pieces"][name] = rec
            store.save_index(); tokens.flush(); np.save(scratch / "done.npy", done)
            json.dump(state, open(state_p, "w"), default=str)
            log(f"pass: {k + 1}/{len(pieces)} {name} verified ({rec['bytes'] / 1e9:.2f} GB, {len(rec['attempts'])} attempt(s), "
                f"{rec['inventory']['hits']} frames kept, {n_enc} clips encoded, scenes complete {int(engine.complete_mask().sum())}/{S})")
    finally:
        store.close()
    meta = {"n_archives_planned": len(pieces), "n_archives_done": len(state["pieces"]), "bytes_streamed": state["bytes_streamed"],
            "pieces": state["pieces"], "stopped": stopped, "sec_total": time.time() - t0, "resumed": resume,
            "n_candidate_scenes": S}
    if stopped or len(state["pieces"]) < len(pieces):
        meta["stopped"] = stopped or "incomplete"
        return meta, None
    # ---- all archives verified: log -> archive map, matching report, shards
    cur_logs, hist_logs, amap = set(), set(), {}
    for name, rec in state["pieces"].items():
        for l in rec["logs"]:
            amap.setdefault(l, []).append(name)
        (cur_logs if rec["kind"] == "current" else hist_logs).update(rec["logs"])
    wlogs = sorted({r["log_name"] for r in recs})
    mask = engine.complete_mask()
    per_log = {}
    for r, m in zip(recs, mask):
        c, n = per_log.get(r["log_name"], (0, 0)); per_log[r["log_name"]] = (c + int(m), n + 1)
    if report == "navtest":
        from ic041.stepchecks import navtest_completeness_report
        seen = set()
        for r in state["pieces"].values():
            seen.update(r["logs"])
        matching = navtest_completeness_report(wlogs, seen, int(mask.sum()), S, per_log)
    else:
        if history_needed is None:
            history_needed = history_needed_by_log(recs)
        matching = window_matching_report(wlogs, cur_logs, hist_logs, history_needed, int(mask.sum()), S, per_log)
    matching["missing"] = engine.missing_summary()
    lc = {"archives_checked": len(state["pieces"]),
          "logs_ascending": sum(r["layout"].get("logs_ascending", False) for r in state["pieces"].values())}
    if any("first_log_as_planned" in r.get("layout", {}) for r in state["pieces"].values()):
        lc["first_log_as_planned"] = sum(r["layout"].get("first_log_as_planned", False) for r in state["pieces"].values())
        lc["logs_outside_expected_range"] = sum(r["layout"].get("n_logs_outside_expected_range", 0) for r in state["pieces"].values())
    if any("logs_unexpected" in r.get("layout", {}) for r in state["pieces"].values()):
        lc["logs_seen_in_plan"] = sum(r["layout"].get("logs_seen_in_plan", 0) for r in state["pieces"].values())
        lc["n_unexpected"] = sum(len(r["layout"].get("logs_unexpected") or []) for r in state["pieces"].values())
    matching["layout_check"] = lc
    json.dump({"note": "logs seen in the streamed archives (all logs listed in each archive, not only window logs)", "archives_streamed": sorted(state["pieces"]),
               "log_to_archives": {l: sorted(v) for l, v in sorted(amap.items())}}, open(small / "log_archive_map.json", "w"), indent=0)
    idx = [i for i in range(S) if mask[i]]
    sel = [recs[i] for i in idx]
    status = np.stack([r["status"] for r in sel]).astype(np.float32) if sel else np.zeros((0, 8), np.float32)
    gt = np.stack([r["future"] for r in sel]).astype(np.float32) if sel else np.zeros((0, 8, 3), np.float32)
    import torch
    dev = next(rel.core.parameters()).device
    nonfinite, first_tokens = 0, []
    for s in range(0, len(sel), shard_size):
        sl = slice(s, s + shard_size)
        arr = np.asarray(tokens[idx[sl]])
        nonfinite += int((~np.isfinite(arr)).sum())
        with torch.no_grad():
            front = rel.core(torch.from_numpy(arr[:, 0]).float().to(dev), torch.from_numpy(status[sl]).to(dev)).cpu().numpy()
        np.savez(out / f"pass01_{s // shard_size:02d}.npz", tokens=arr, status=status[sl], gt=gt[sl], front_traj=front,
                 ego_pose=np.stack([r["ego_pose_global"] for r in sel[sl]]), token=np.array([r["token"] for r in sel[sl]]),
                 log_name=np.array([r["log_name"] for r in sel[sl]]), map_location=np.array([r["map_location"] for r in sel[sl]]))
    with open(out / "pass01_paths.txt", "w") as f:  # metadata paths of complete scenes (for build_train_manifest.py)
        for r in sel:
            f.write("\n".join(r[f"path_{v}{sfx}"] for v in VIEWS for sfx in ("", "_prev")) + "\n")
    meta.update({"n_scenes": len(sel), "nonfinite_tokens": nonfinite, "n_dropped_missing_frames": S - len(sel), "matching": matching,
                 "archives_verified": True, "n_attempts_total": sum(len(r["attempts"]) for r in state["pieces"].values())})
    json.dump(meta, open(out / "pass01_meta.json", "w"), indent=1, default=str)
    c1 = None
    have = [(k, i) for k, i in enumerate(idx) if i in cand][:n_c1]
    if have:
        c1 = {"clips": np.stack([cand[i] for _, i in have]), "tokens_f0": np.stack([np.asarray(tokens[i, 0]) for _, i in have]),
              "status": np.stack([status[k] for k, _ in have]), "tokens": [sel[k]["token"] for k, _ in have]}
    return meta, c1


def history_needed_by_log(recs):
    """{log: True if some previous frame of its scenes is not a current frame of the log}. Metadata only."""
    cur, need = {}, {}
    for r in recs:
        cur.setdefault(r["log_name"], set()).update(r[f"path_{v}"] for v in VIEWS)
    for r in recs:
        l = r["log_name"]
        need[l] = need.get(l, False) or any(r[f"path_{v}_prev"] not in cur[l] for v in VIEWS)
    return need


def load_plan(path):
    return json.load(open(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True); ap.add_argument("--meta-dir", required=True); ap.add_argument("--filter-yaml", required=True)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--drivejepa-dir", required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--scratch", default="scratch")
    ap.add_argument("--base-url", default=HF); ap.add_argument("--arch", default="vit_large"); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import yaml
    from ic041.released import load_released, CKPT_SHA256
    from ic041.scene_meta import iter_scenes
    plan = load_plan(a.plan)
    flt = yaml.safe_load(open(a.filter_yaml))
    wl = window_log_set(plan, flt["log_names"])
    recs = list(iter_scenes(Path(a.meta_dir), sorted(wl), flt["tokens"]))
    rel = load_released(a.ckpt, a.drivejepa_dir, a.device, a.arch, CKPT_SHA256 if a.arch == "vit_large" else None)
    try:
        meta, _ = run_pass(plan["pieces"], recs, rel, Path(a.out_dir), Path(a.scratch), base_url=a.base_url)
    except TruncatedStream as e:
        print("STOP", e.reason, json.dumps(e.attempts, default=str)[:2000]); sys.exit(3)
    print(json.dumps({k: meta.get(k) for k in ("n_scenes", "n_dropped_missing_frames", "sec_total", "bytes_streamed")}), meta.get("matching", {}).get("pass"))


def window_log_set(plan, all_logs):
    """Log names of the windows of a plan (rank ranges of the sorted navtrain log list)."""
    s = sorted(all_logs)
    out = set()
    for w in plan["windows"]:
        out.update(s[w["rank_start"]:w["rank_end"]])
    return out


if __name__ == "__main__":
    main()
