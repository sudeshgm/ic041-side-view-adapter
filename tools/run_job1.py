#!/usr/bin/env python3
"""Job 1 orchestrator (notebook entry point): environment report, checkpoint, metadata, Step 0, single-pass windowed extraction
(every archive that can hold a window log is streamed once; frames are matched across archives), manifests, checks C1-C3, small
outputs. Re-running the same command in the same session continues after the last verified archive; a finished pass is not redone.

Per-scene features go to --private-dir (never copied anywhere); small outputs go to --small-dir and are bundled in
small_outputs.tar.gz. See gpu_jobs/extract_features_train.md for the notebook recipe and the list of returned files.
"""
import argparse, csv, glob, hashlib, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from ic041.envinfo import env_report
from ic041.data import file_sha256, load_shards
from ic041.scene_meta import iter_scenes
from ic041.released import CKPT_SHA256
from tools.extract_features import run_pass, curl_stream, HF, TruncatedStream, window_log_set, history_needed_by_log, piece_name

CKPT_URL = "https://huggingface.co/datasets/LinhanWang/Drive-JEPA/resolve/main/drive_jepa_perception_free_agent_vitl.ckpt"
META_URL = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_trainval.tgz"
METADATA_BYTES = 7_052_210_642
STREAM_LIMIT_BYTES = 240 * 10**9


class Log:
    def __init__(self, path: Path):
        self.f = open(path, "a")
    def __call__(self, *a):
        line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
        print(line, flush=True); self.f.write(line + "\n"); self.f.flush()


def import_previous(src: Path, private: Path, small: Path) -> int:
    """Copy files of an earlier run that this run does not have yet (never overwrites)."""
    import shutil
    n = 0
    for sub, dst in (("private", private), ("small", small)):
        d = src / sub
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if p.is_file() and not (dst / p.name).exists() and p.name != "log.txt":
                shutil.copy2(p, dst / p.name); n += 1
    return n


def write_status(small: Path, **kw):
    p = small / "status.json"
    cur = json.load(open(p)) if p.exists() else {}
    cur.update(kw, updated_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
    json.dump(cur, open(p, "w"), indent=1)
    (small / "status.txt").write_text(" ".join(f"{k}={v}" for k, v in cur.items() if not isinstance(v, (dict, list))) + "\n")


def free_gb(path) -> float:
    return round(shutil.disk_usage(path).free / 1e9, 1)


def pick_scratch(arg, work: Path, kaggle_temp: str = "/kaggle/temp", tmp_root: str = "/tmp", min_free_gb: float = 0.0):
    """Scratch for the frame store (about 30-50 GB), the token memmap (about 5 GB) and, by default, the checkpoint and metadata.
    Order: an explicit path; /kaggle/temp when present and writable; ``<tmp_root>/ic041_scratch`` when that disk has at least
    ``min_free_gb`` free (on Kaggle /tmp is a large disk, unlike the 20 GB /kaggle/working); else a folder under the working
    directory (which then shares the small 20 GB disk with the features)."""
    if arg:
        return Path(arg), "explicit"
    kt = Path(kaggle_temp)
    if kt.is_dir() and os.access(kt, os.W_OK):
        return kt / "ic041_scratch", "kaggle_temp"
    tr = Path(tmp_root)
    if tr.is_dir() and os.access(tr, os.W_OK) and free_gb(tr) >= min_free_gb:
        return tr / "ic041_scratch", "tmp"
    return work / "scratch", "fallback_under_working_dir"


def pass_meta_files(private: Path):
    return sorted(private.glob("pass*_meta.json"))


def write_checks_md(small: Path, private: Path, final: str, extra=()):
    """checks.md: written on every exit path from whatever exists, so a tarball with a readable summary always comes back."""
    L = ["# Job 1 checks", "", f"Status: **{final}**", ""]
    s0p = small / "step0_stats.json"
    if s0p.exists():
        s0 = json.load(open(s0p))
        L.append(f"- Step 0: **{'PASS' if s0.get('pass') else 'FAIL'}** (" + ", ".join(f"{k}={'ok' if s0[k].get('pass') else 'FAIL'}" for k in sorted(s0) if k.startswith('item')) + ")")
        crit = s0.get("item4_side_crops", {}).get("criteria")
        if isinstance(crit, dict):
            L.append("  - side-crop criteria: " + ", ".join(f"{k}={v}" for k, v in crit.items()))
    else:
        L.append("- Step 0: not completed")
    c1p = small / "c1.json"
    if c1p.exists():
        c1 = json.load(open(c1p))
        L.append(f"- C1 end to end vs cached (max |x|,|y| difference {c1.get('max_abs_diff_xy_m')} m, tolerance 0.01 m): **{'PASS' if c1.get('pass') else 'FAIL'}**")
    else:
        L.append("- C1: not run")
    for p in pass_meta_files(private):
        m = json.load(open(p)); mt = m.get("matching", {}); lc = mt.get("layout_check", {})
        L.append(f"- single pass: {m['n_archives_done']}/{m['n_archives_planned']} archives verified ({m.get('n_attempts_total')} attempts, "
                 f"{m.get('bytes_streamed')} bytes streamed), complete scenes {m['n_scenes']} of {m['n_candidate_scenes']} candidates "
                 f"(dropped {m['n_dropped_missing_frames']}); non-finite tokens {m.get('nonfinite_tokens')}")
        L.append(f"  - P1 window logs matched {mt.get('log_overlap_fraction')} ({mt.get('window_logs_matched')}/{mt.get('window_logs')}), "
                 f"P2 complete fraction {mt.get('complete_fraction')} ({mt.get('n_complete_scenes')}/{mt.get('n_candidate_scenes_in_window_logs')}): "
                 f"{'PASS' if mt.get('pass') else 'FAIL'}; per-log complete fraction {mt.get('per_log_complete_fraction')}")
        L.append(f"  - layout check (diagnostic): first log as planned {lc.get('first_log_as_planned')}/{lc.get('archives_checked')}, "
                 f"logs ascending {lc.get('logs_ascending')}/{lc.get('archives_checked')}, logs outside expected range {lc.get('logs_outside_expected_range')}; "
                 f"missing frames {mt.get('missing')}")
    for p in sorted(small.glob("pass*_stream_failure.json")):
        f = json.load(open(p))
        L.append(f"- archive {f.get('piece')}: **{f['reason']}** after {len(f['attempts'])} attempt(s), {f['bytes_streamed']} bytes streamed in total; "
                 f"P1/P2 not scored (archive unverified)")
    for p in sorted(small.glob("pass*_incomplete.json")):
        f = json.load(open(p))
        L.append(f"- pass incomplete: **{f['reason']}**: {f['n_archives_done']}/{f['n_archives_planned']} archives done, {f['bytes_streamed']} bytes streamed; "
                 f"P1/P2 not scored (matching is evaluated after all archives of the windows)")
    L += list(extra)
    (small / "checks.md").write_text("\n".join(L) + "\n")


def write_run_meta(a, small: Path):
    meta = {"checkpoint_sha256": a.ckpt_sha256, "args": {k: v for k, v in vars(a).items()}, "packages": pkg_versions(),
            "git": {"ic041_repo": git_head(REPO), "drive_jepa": git_head(Path(a.drivejepa_dir)), "navsim": git_head(Path(a.navsim_dir)) if a.navsim_dir else None}}
    json.dump(meta, open(small / "run_meta.json", "w"), indent=1, default=str)


def write_sums(small: Path, private: Path):
    sums = [f"{file_sha256(str(p))}  {p.name}" for p in sorted(private.glob("*_[0-9][0-9].npz"))]
    (small / "SHA256SUMS.txt").write_text("\n".join(sums) + ("\n" if sums else ""))


def write_stop_outputs(a, small: Path, private: Path, final: str, log):
    """Everything that can still be written when the run stops early, then the tarball (never raises)."""
    for fn, args in ((write_run_meta, (a, small)), (write_sums, (small, private)), (write_checks_md, (small, private, final))):
        try:
            fn(*args)
        except Exception as e:  # keep going: a tarball must come back
            log(f"warning: {fn.__name__} failed: {type(e).__name__}: {e}")
    try:
        bundle(small, private)
    except Exception as e:
        log(f"warning: bundle failed: {type(e).__name__}: {e}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/kaggle/working" if os.path.isdir("/kaggle/working") else "job1_work")
    ap.add_argument("--private-dir"); ap.add_argument("--small-dir"); ap.add_argument("--scratch")
    ap.add_argument("--drivejepa-dir", required=True); ap.add_argument("--navsim-dir", help="NAVSIM checkout (scene-filter YAML)")
    ap.add_argument("--filter-yaml"); ap.add_argument("--ckpt"); ap.add_argument("--meta-dir")
    ap.add_argument("--meta-src", default=META_URL); ap.add_argument("--ckpt-url", default=CKPT_URL)
    ap.add_argument("--base-url", default=HF); ap.add_argument("--arch", default="vit_large")
    ap.add_argument("--session-seconds", type=int, default=9 * 3600, help="limit shown by the notebook page (conservative default 9 h)")
    ap.add_argument("--reserve-seconds", type=int, default=1800)
    ap.add_argument("--assumed-mb-per-s", type=float, default=30.0, help="conservative streaming speed used to decide whether the next archive still fits in the session (measured on Kaggle: about 79 MB/s)")
    ap.add_argument("--plan", default=str(REPO / "evidence/window_plan.json"), help="log windows and the archives that can hold them (tools/plan_windows.py)")
    ap.add_argument("--stream-limit-gb", type=float, default=STREAM_LIMIT_BYTES / 1e9, help="total bytes streamed in the run, retried bytes included")
    ap.add_argument("--head-mb", type=int, default=300); ap.add_argument("--expected-scenes", type=int, default=103_288)
    ap.add_argument("--allow-cpu", action="store_true"); ap.add_argument("--min-free-gb", type=float, default=15.0)
    ap.add_argument("--min-scratch-gb", type=float, default=60.0, help="free space required where the frame store (about 30-50 GB) is kept")
    ap.add_argument("--max-attempts", type=int, default=3, help="attempts per archive before stopping with truncated_stream")
    ap.add_argument("--retry-wait", type=float, default=10.0); ap.add_argument("--no-internet-check", action="store_true")
    ap.add_argument("--ckpt-sha256", default=CKPT_SHA256); ap.add_argument("--train-n", type=int, default=20000); ap.add_argument("--val-n", type=int, default=2000)
    ap.add_argument("--resume-from", help="output folder of an earlier run (e.g. a previous notebook version mounted as input): copies its private/ and small/ files that are missing here")
    ap.add_argument("--skip-step0-archives", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    t_start = time.time()
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    private = Path(a.private_dir or work / "private"); small = Path(a.small_dir or work / "small")
    scratch, scratch_kind = pick_scratch(a.scratch, work, min_free_gb=a.min_scratch_gb)
    for d in (private, small, scratch):
        d.mkdir(parents=True, exist_ok=True)
    log = Log(small / "log.txt")
    if a.resume_from:
        n_copied = import_previous(Path(a.resume_from), private, small)
        log(f"resume: copied {n_copied} files from {a.resume_from}")
    write_status(small, final="running")
    filt = Path(a.filter_yaml or Path(a.navsim_dir) / "navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml")
    # checkpoint (3.7 GB) and metadata (about 1 GB kept) are re-creatable, so they live on the scratch disk, not in the 20 GB working dir
    meta_dir = Path(a.meta_dir or scratch / "meta/trainval"); ckpt = Path(a.ckpt or scratch / "drive_jepa_perception_free_agent_vitl.ckpt")
    stream_limit = int(a.stream_limit_gb * 1e9)
    done = json.load(open(small / "status.json")).get("phases_done", []) if (small / "status.json").exists() else []

    def stop(final, msg, rc):
        write_status(small, final=final, phases_done=done); log("STOP:", msg)
        write_stop_outputs(a, small, private, final, log)
        return rc

    # ---- A. environment
    rep = env_report(check_internet=not a.no_internet_check, session_seconds=a.session_seconds,
                     disk_paths=(str(work), str(scratch), "/kaggle/working", "/kaggle/temp", "/tmp"))
    rep["scratch"] = {"path": str(scratch), "kind": scratch_kind, "free_gb": free_gb(scratch), "min_required_gb": a.min_scratch_gb}
    json.dump(rep, open(small / "env_report.json", "w"), indent=1)
    log("ENV", json.dumps({k: rep[k] for k in ("gpu", "disk", "memory", "internet_ok", "scratch") if k in rep}))
    if scratch_kind == "fallback_under_working_dir":
        log("scratch: neither /kaggle/temp nor a large /tmp is available; using a folder under the working directory (shares the small disk with the features)")
    if not a.no_internet_check and not rep.get("internet_ok"):
        return stop("stopped:no_internet", "internet is off or a host is unreachable", 2)
    device = "cuda" if rep["gpu"].get("cuda_available") else "cpu"
    if device == "cpu" and not a.allow_cpu:
        return stop("stopped:no_gpu", "no GPU visible", 2)
    free = free_gb(work)
    if free < a.min_free_gb:
        return stop("stopped:low_disk", f"only {free} GB free in {work} (< {a.min_free_gb})", 2)
    if rep["scratch"]["free_gb"] < a.min_scratch_gb:
        return stop("stopped:low_scratch", f"only {rep['scratch']['free_gb']} GB free in {scratch} (< {a.min_scratch_gb})", 2)
    log(f"device={device} session_seconds={a.session_seconds} free_work_gb={free} free_scratch_gb={rep['scratch']['free_gb']} ({scratch_kind})")
    streamed = 0

    # ---- B. checkpoint
    if not ckpt.exists():
        log("downloading checkpoint")
        r = subprocess.run(["curl", "-sSL", "--http1.1", "-C", "-", "--connect-timeout", "30", "--retry", "5", "--retry-all-errors", "--retry-delay", "5",
                            "-o", str(ckpt), a.ckpt_url])
        streamed += 3_720_285_081
        if r.returncode != 0:
            return stop("stopped:ckpt_download", f"checkpoint download failed (curl exit {r.returncode})", 2)
    if a.ckpt_sha256:
        got = file_sha256(str(ckpt))
        (small / "ckpt_sha256.txt").write_text(f"{got}  {ckpt.name}\n")
        if got != a.ckpt_sha256:
            return stop("stopped:ckpt_hash", f"checkpoint hash differs: {got}", 2)

    # ---- C. metadata
    if not (meta_dir.exists() and len(list(meta_dir.glob("*.pkl"))) >= 1):
        import yaml
        from tools.fetch_navtrain_meta import extract
        keep = set(yaml.safe_load(open(filt))["log_names"])
        log("streaming trainval metadata (keeps navtrain logs only)")
        if a.meta_src.startswith(("http", "file:")):
            ms = curl_stream(a.meta_src)
            try:
                res = extract(ms, keep, meta_dir)
                minfo = ms.finish(strict=False)
            except Exception as e:  # truncated or corrupt metadata stream
                ms.close()
                return stop("stopped:metadata_download", f"metadata stream failed: {type(e).__name__}: {e}", 2)
            finally:
                ms.close()
            if minfo["returncode"] != 0:
                return stop("stopped:metadata_download", f"metadata stream ended with curl exit {minfo['returncode']}: {minfo['stderr'].strip()[-200:]}", 2)
            streamed += minfo["bytes"]
        else:
            with open(a.meta_src, "rb") as f:
                res = extract(f, keep, meta_dir)
        log("metadata", res)
        if res["pickles_kept"] != res["logs_wanted"]:
            return stop("stopped:metadata_incomplete", f"kept {res['pickles_kept']} of {res['logs_wanted']} pickles", 2)

    # ---- load released model, Step 0
    from ic041.released import load_released
    rel = load_released(str(ckpt), a.drivejepa_dir, device, a.arch, a.ckpt_sha256 if a.ckpt_sha256 else None)
    s0p = small / "step0_stats.json"
    if "step0" in done and s0p.exists() and json.load(open(s0p)).get("pass"):
        log("Step 0 already passed (resume)")
    else:
        from tools.step0_checks import run_step0
        log("Step 0")
        st = run_step0(rel, a.arch, str(meta_dir), str(filt), a.drivejepa_dir, small, a.base_url, 1, a.head_mb * 1_000_000, a.expected_scenes, repo_root=str(REPO))
        log("Step 0", "PASS" if st["pass"] else "FAIL")
        streamed += 2 * a.head_mb * 10**6
        if not st["pass"]:
            return stop("stopped:step0_failed", "see step0_report.md", 1)
        done.append("step0"); write_status(small, phases_done=done)

    # ---- single pass over the archives of the windows
    import yaml
    flt = yaml.safe_load(open(filt))
    plan = json.load(open(a.plan))
    wl = window_log_set(plan, flt["log_names"])
    recs = list(iter_scenes(meta_dir, sorted(wl), flt["tokens"]))
    recs_all = recs
    log(f"windows: {len(plan['windows'])} windows, {len(wl)} logs, {len(recs)} candidate scenes; {plan['n_pieces']} archives, {plan['bytes_pieces'] / 1e9:.1f} GB")
    pieces = plan["pieces"]
    dropped, stop_reason, c1 = {}, None, None
    meta_p = private / "pass01_meta.json"
    if meta_p.exists():
        meta = json.load(open(meta_p)); streamed += meta.get("bytes_streamed", 0)
        log("pass already complete (resume): scenes", meta["n_scenes"])
    else:
        def should_stop(p, bytes_so_far):
            left = a.session_seconds - (time.time() - t_start)
            est = p["size"] / (a.assumed_mb_per_s * 1e6)
            if left < est + a.reserve_seconds:
                return f"time (left {left:.0f}s < estimate {est:.0f}s + reserve)"
            if streamed + bytes_so_far + p["size"] > stream_limit:
                return f"stream_limit ({(streamed + bytes_so_far + p['size']) / 1e9:.1f} GB > {a.stream_limit_gb:.0f} GB)"
            if free_gb(scratch) < 5:
                return f"low_scratch ({free_gb(scratch)} GB free in {scratch})"
            return None
        try:
            meta, c1 = run_pass(pieces, recs, rel, private, scratch, small, a.base_url, max_attempts=a.max_attempts, retry_wait=a.retry_wait,
                                budget_bytes=stream_limit - streamed, should_stop=should_stop, log=log, history_needed=history_needed_by_log(recs))
        except TruncatedStream as e:
            streamed += getattr(e, "bytes_total_pass", e.bytes_streamed)
            json.dump({"piece": e.piece, "reason": e.reason, "bytes_streamed": getattr(e, "bytes_total_pass", e.bytes_streamed), "attempts": e.attempts,
                       "note": "P1/P2 were not scored: an archive was not verified"}, open(small / "pass01_stream_failure.json", "w"), indent=1, default=str)
            log(f"{e.piece}: {e.reason} after {len(e.attempts)} attempt(s)")
            write_status(small, streamed_gb=round(streamed / 1e9, 1), extraction_stop=e.reason)
            return stop("stopped:" + e.reason, e.reason, 1)
        streamed += meta["bytes_streamed"]
        if meta.get("stopped"):
            json.dump({"reason": meta["stopped"], "n_archives_done": meta["n_archives_done"], "n_archives_planned": meta["n_archives_planned"],
                       "bytes_streamed": meta["bytes_streamed"]}, open(small / "pass01_incomplete.json", "w"), indent=1)
            write_status(small, extraction_stop=meta["stopped"], streamed_gb=round(streamed / 1e9, 1))
            return stop("stopped:" + meta["stopped"].split(" ")[0], meta["stopped"], 1)
    dropped[1] = meta["n_dropped_missing_frames"]
    total = meta["n_scenes"]
    log(f"pass: scenes={total} dropped={meta['n_dropped_missing_frames']} bytes={meta['bytes_streamed']} matching={meta['matching']} sec={meta['sec_total']:.0f}")
    write_status(small, scenes_total=total, streamed_gb=round(streamed / 1e9, 1), phases_done=done)
    if c1 is not None and not (small / "c1.json").exists():
        run_c1(rel, a, c1, small, private)
    c1r = json.load(open(small / "c1.json")) if (small / "c1.json").exists() else None
    if meta["nonfinite_tokens"] > 0:
        stop_reason = "nonfinite_tokens"
    elif c1r is not None and not c1r.get("pass"):
        stop_reason = "c1_failed"
    elif not meta["matching"]["pass"]:
        stop_reason = "matching_failed"
    log("extraction stopped:", stop_reason, "scenes", total)
    write_status(small, scenes_total=total, extraction_stop=stop_reason, streamed_gb=round(streamed / 1e9, 1))
    if stop_reason:
        return stop("stopped:" + stop_reason, stop_reason, 1)
    if total == 0:
        return stop("stopped:no_scenes", "no complete scenes", 1)

    # ---- manifests, shards, checks
    try:
        finalize(a, small, private, meta_dir, filt, dropped, recs_all, final="complete")
    except Exception as e:  # still return the tarball
        return stop("failed:finalize", f"{type(e).__name__}: {e}", 1)
    write_status(small, final="complete")
    bundle(small, private)
    log("DONE; small outputs in", small)
    return 0


def run_c1(rel, a, c1, small: Path, private: Path):
    from ic041.upstream import build_upstream_model
    from ic041.checks import c1_end_to_end
    import torch
    log = Log(small / "log.txt")
    try:
        enc = rel.encoder32
        model = build_upstream_model(a.drivejepa_dir, enc, rel.state_dict, rel.dim).to(rel.device)
        res = c1_end_to_end(model, rel.core, c1["clips"], c1["tokens_f0"], c1["status"], rel.device)
        res["tokens"] = c1["tokens"]
    except Exception as e:  # report, do not hide
        res = {"pass": False, "error": f"{type(e).__name__}: {e}"}
    json.dump(res, open(small / "c1.json", "w"), indent=1)
    log("C1", {k: v for k, v in res.items() if k != "tokens"})


def finalize(a, small, private, meta_dir, filt, dropped, recs_all, final="complete"):
    from tools.build_train_manifest import build, write_csv, counts
    paths = set()
    for p in sorted(private.glob("pass*_paths.txt")):
        paths |= set(p.read_text().split())
    recs, train, val, n = build(meta_dir, filt, paths, a.train_n, a.val_n)
    write_csv(small / "manifest_train.csv", train); write_csv(small / "manifest_val.csv", val)
    cj = counts(recs, train, val, n); json.dump(cj, open(small / "manifest_counts.json", "w"), indent=1)
    # reduced manifests (no image paths) are small enough to return
    for nm, rs in (("train", train), ("val", val)):
        with open(small / f"manifest_{nm}_tokens.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["token", "log_name", "timestamp", "map_location"])
            for r in rs:
                w.writerow([r["token"], r["log_name"], r["timestamp"], r["map_location"]])
    for nm in ("manifest_train.csv", "manifest_val.csv"):
        os.replace(small / nm, private / nm)  # full manifests (with image paths) stay with the features
    from ic041.data import select_by_tokens, write_shards
    data = load_shards(str(private / "pass*_[0-9][0-9].npz"))
    for nm, rs in (("train", train), ("val", val)):
        toks = [r["token"] for r in rs]
        d = select_by_tokens(data, toks)
        write_shards(d, str(private / nm))
        if nm == "train":
            from ic041.checks import c2_token_health
            c2 = c2_token_health(d["tokens"]); json.dump(c2, open(small / "c2.json", "w"), indent=1)
    write_sums(small, private)
    from ic041.checks import c3_counts
    c3 = c3_counts(train, val, dropped); json.dump(c3, open(small / "c3.json", "w"), indent=1)
    c2 = json.load(open(small / "c2.json"))
    extra = [f"- C2 token health (criteria S1-S5 on training tokens, {c2['n_scenes']} scenes): **{'PASS' if c2['pass'] else 'FAIL'}**; criteria {c2['criteria']}",
             f"- C3 counts: train {c3['train']['scenes']} scenes / {c3['train']['logs']} logs; val {c3['val']['scenes']} scenes / {c3['val']['logs']} logs; "
             f"train-val log overlap {c3['train_val_log_overlap']}; dropped {c3['dropped_scenes']}",
             "- C4 timings and bytes: `pass01_meta.json` (per archive: `bytes`, attempts with `sec`, `sec_encode`; `sec_total`, `bytes_streamed`) and `status.json`."]
    write_checks_md(small, private, final, extra)
    write_run_meta(a, small)


def git_head(p: Path):
    try:
        return subprocess.run(["git", "-C", str(p), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    except Exception:
        return None


def pkg_versions():
    from importlib.metadata import version, PackageNotFoundError
    out = {}
    for p in ("torch", "torchvision", "numpy", "scipy", "pandas", "PyYAML", "pillow", "opencv-python-headless", "opencv-python", "einops", "timm", "pytest"):
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            pass
    out["python"] = sys.version.split()[0]
    return out


def bundle(small: Path, private: Path):
    """Collect the small outputs (<= 20 MB, no per-scene features) into small_outputs.tar.gz."""
    pat = ("*.json", "*.md", "*.txt", "*_tokens.csv")
    files = sorted({p for g in pat for p in small.glob(g)})
    files += sorted(p for p in private.glob("pass*_meta.json"))
    tgz = small / "small_outputs.tar.gz"
    with tarfile.open(tgz, "w:gz") as tf:
        for p in files:
            tf.add(p, arcname=p.name)
    size = tgz.stat().st_size
    assert size < 20 * 1024 * 1024, f"small bundle too large: {size}"
    return tgz


if __name__ == "__main__":
    sys.exit(main())
