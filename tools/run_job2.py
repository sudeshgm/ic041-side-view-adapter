#!/usr/bin/env python3
"""Job 2 orchestrator (notebook entry point): environment report, attached checkpoint (SHA-256 checked, never downloaded),
navtest metadata, Step 0 on navtest, single pass over the 32 navtest camera archives, completeness N1–N2, checks C1–C2,
navtest manifest, small outputs.

Per-scene features go to --private-dir (never copied anywhere); small outputs go to --small-dir and are bundled in
small_outputs.tar.gz. See gpu_jobs/extract_features_navtest.md.

If a session ends before the pass finishes, the job stops and reports; it does not start a new session that re-streams
archives already read, and it does not restart the pass from the first archive. Continuing after the last verified
archive in the *same* session (scratch still present) is allowed.
"""
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from ic041.envinfo import env_report
from ic041.data import file_sha256, load_shards
from ic041.scene_meta import iter_scenes
from ic041.released import CKPT_SHA256
from ic041.checks import c2_token_health
from tools.extract_features import run_pass, curl_stream, TruncatedStream
from tools.run_job1 import (
    Log, import_previous, write_status, free_gb, pick_scratch, write_run_meta, write_sums, bundle,
    write_stop_outputs, run_c1,
)

META_URL = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_test.tgz"
META_BYTES = 476_034_809
META_SHA256 = "871ba786da584e03f5151924674ab006e83782f796a979ee5dd144b5c6dca1ab"
EXPECTED_NAVTEST_SCENES = 12_146
STREAM_LIMIT_BYTES = 131_338_495_073
STREAM_LIMIT_GB = STREAM_LIMIT_BYTES / 1e9  # 131.338495073; display only — enforcement uses STREAM_LIMIT_BYTES


def resolve_stream_limit_bytes(stream_limit_gb=None, stream_limit_bytes=None) -> int:
    """Return the integer byte cap.

    The documented default is ``STREAM_LIMIT_BYTES`` exactly. It is not obtained by
    ``int(round(gb * 1e9))``. The display value 131.338495073 and ``STREAM_LIMIT_GB``
    also resolve to the same integer.
    """
    if stream_limit_bytes is not None:
        return int(stream_limit_bytes)
    if stream_limit_gb is None or stream_limit_gb == STREAM_LIMIT_GB or stream_limit_gb == float("131.338495073"):
        return STREAM_LIMIT_BYTES
    return int(round(stream_limit_gb * 1e9))



class HashingReader:
    """Wrap a binary file object, counting bytes and SHA-256 of everything read."""

    def __init__(self, f):
        self.f, self.h, self.n = f, hashlib.sha256(), 0

    def read(self, n=-1):
        b = self.f.read(n)
        self.h.update(b)
        self.n += len(b)
        return b

    def sha256(self):
        return self.h.hexdigest()


def accept_attached_checkpoint(path, expected_sha256: str, small: Path, hasher=file_sha256):
    """Use a local checkpoint file only. Never downloads.

    Returns ``(Path, None)`` on success. On failure returns ``(None, status)`` where status is
    ``stopped:ckpt_missing`` (no file given or the path is not a file) or ``stopped:ckpt_hash``
    (SHA-256 does not equal the pinned value in CHECKSUMS.md). When the file exists, its hash is
    written to ``small/ckpt_sha256.txt`` before the comparison so a mismatch still leaves a record.
    This runs before Step 0.
    """
    if path is None or str(path).strip() == "":
        return None, "stopped:ckpt_missing"
    p = Path(path)
    if not p.is_file():
        return None, "stopped:ckpt_missing"
    got = hasher(str(p))
    (small / "ckpt_sha256.txt").write_text(f"{got}  {p.name}\n")
    if expected_sha256 and got != expected_sha256:
        return None, "stopped:ckpt_hash"
    return p, None


def write_checks_md_job2(small: Path, private: Path, final: str, extra=()):
    L = ["# Job 2 checks", "", f"Status: **{final}**", ""]
    s0p = small / "step0_stats.json"
    if s0p.exists():
        s0 = json.load(open(s0p))
        L.append(f"- Step 0: **{'PASS' if s0.get('pass') else 'FAIL'}** (" + ", ".join(
            f"{k}={'ok' if s0[k].get('pass') else 'FAIL'}" for k in sorted(s0) if k.startswith("item")) + ")")
        crit = s0.get("item4_side_crops", {}).get("criteria")
        if isinstance(crit, dict):
            L.append("  - side-crop criteria: " + ", ".join(f"{k}={v}" for k, v in crit.items()))
    else:
        L.append("- Step 0: not completed")
    c1p = small / "c1.json"
    if c1p.exists():
        c1 = json.load(open(c1p))
        L.append(f"- C1 end to end vs cached (max |x|,|y| difference {c1.get('max_abs_diff_xy_m')} m, tolerance 0.01 m): "
                 f"**{'PASS' if c1.get('pass') else 'FAIL'}**")
    else:
        L.append("- C1: not run")
    from tools.run_job1 import pass_meta_files
    for p in pass_meta_files(private):
        m = json.load(open(p)); mt = m.get("matching", {}); lc = mt.get("layout_check", {})
        L.append(f"- single pass: {m['n_archives_done']}/{m['n_archives_planned']} archives verified ({m.get('n_attempts_total')} attempts, "
                 f"{m.get('bytes_streamed')} bytes streamed), complete scenes {m['n_scenes']} of {m['n_candidate_scenes']} candidates "
                 f"(dropped {m['n_dropped_missing_frames']}); non-finite tokens {m.get('nonfinite_tokens')}")
        L.append(f"  - N1 logs seen {mt.get('navtest_logs_seen')}/{mt.get('navtest_logs')} (fraction {mt.get('log_fraction')}), "
                 f"N2 complete {mt.get('n_complete_scenes')}/{mt.get('n_candidate_scenes')} (fraction {mt.get('complete_fraction')}): "
                 f"{'PASS' if mt.get('pass') else 'FAIL'}; per-log complete fraction {mt.get('per_log_complete_fraction')}")
        L.append(f"  - layout check (diagnostic): logs in the planned shard list, unexpected {lc.get('n_unexpected')}, "
                 f"logs ascending {lc.get('logs_ascending')}/{lc.get('archives_checked')}; missing frames {mt.get('missing')}")
    for p in sorted(small.glob("pass*_stream_failure.json")):
        f = json.load(open(p))
        L.append(f"- archive {f.get('piece')}: **{f['reason']}** after {len(f['attempts'])} attempt(s), {f['bytes_streamed']} bytes streamed in total; "
                 f"N1/N2 not scored (archive unverified)")
    for p in sorted(small.glob("pass*_incomplete.json")):
        f = json.load(open(p))
        L.append(f"- pass incomplete: **{f['reason']}**: {f['n_archives_done']}/{f['n_archives_planned']} archives done, {f['bytes_streamed']} bytes streamed; "
                 f"N1/N2 not scored (completeness is evaluated after all 32 archives)")
    L += list(extra)
    (small / "checks.md").write_text("\n".join(L) + "\n")


def write_stop_outputs_job2(a, small: Path, private: Path, final: str, log):
    for fn, args in ((write_run_meta, (a, small)), (write_sums, (small, private)), (write_checks_md_job2, (small, private, final))):
        try:
            fn(*args)
        except Exception as e:
            log(f"warning: {fn.__name__} failed: {type(e).__name__}: {e}")
    try:
        bundle(small, private)
    except Exception as e:
        log(f"warning: bundle failed: {type(e).__name__}: {e}")


def finalize_job2(a, small: Path, private: Path, recs, dropped, final="complete"):
    """Write the navtest manifest (no train/val cut), C2 on 2,000 scenes, C3 counts, checksums, checks.md."""
    want = [r["token"] for r in recs]
    # reduced manifest (no image paths) comes back; the full one stays with the features
    with open(small / "manifest_navtest_tokens.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["token", "log_name", "timestamp", "map_location"])
        for r in recs:
            w.writerow([r["token"], r["log_name"], r["timestamp"], r["map_location"]])
    with open(private / "manifest_navtest.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["token", "log_name", "timestamp", "map_location", "path_F0", "path_L0", "path_R0"])
        for r in recs:
            w.writerow([r["token"], r["log_name"], r["timestamp"], r["map_location"], r["path_F0"], r["path_L0"], r["path_R0"]])
    logs = sorted({r["log_name"] for r in recs})
    maps = sorted({r["map_location"] for r in recs})
    counts = {
        "navtest_filter_tokens": EXPECTED_NAVTEST_SCENES,
        "scenes": len(recs),
        "logs": len(logs),
        "maps": maps,
        "dropped_scenes": dropped,
        "missing_filter_tokens": EXPECTED_NAVTEST_SCENES - len(recs),
    }
    json.dump(counts, open(small / "manifest_counts.json", "w"), indent=1)
    data = load_shards(str(private / "pass*_[0-9][0-9].npz"))
    # C2: first 2,000 scenes in SHA-256(token + "ic041") order (fixed, not chosen on scores)
    order = sorted(range(len(recs)), key=lambda i: hashlib.sha256((recs[i]["token"] + "ic041").encode()).hexdigest())
    c2_idx = order[:2000]
    tok = data["tokens"]
    # align shard rows to recs by token
    tok_to_i = {t: j for j, t in enumerate(data["token"].tolist() if hasattr(data["token"], "tolist") else list(data["token"]))}
    sel = []
    for i in c2_idx:
        j = tok_to_i.get(recs[i]["token"])
        if j is not None:
            sel.append(tok[j])
    c2 = c2_token_health(np.stack(sel) if sel else np.zeros((0, 3, 128, 256), np.float16))
    json.dump(c2, open(small / "c2.json", "w"), indent=1)
    c3 = {"scenes": counts["scenes"], "logs": counts["logs"], "maps": maps, "dropped_scenes": dropped,
          "missing_filter_tokens": counts["missing_filter_tokens"],
          "pass": bool(counts["scenes"] == EXPECTED_NAVTEST_SCENES and counts["logs"] == 136
                       and counts["missing_filter_tokens"] == 0 and dropped.get("1", 0) == 0)}
    json.dump(c3, open(small / "c3.json", "w"), indent=1)
    write_sums(small, private)
    extra = [
        f"- C2 token health (criteria S1–S5 on 2,000 navtest scenes, SHA-256(token + \"ic041\") order): "
        f"**{'PASS' if c2['pass'] else 'FAIL'}**; criteria {c2['criteria']}",
        f"- C3 counts: navtest {c3['scenes']} scenes / {c3['logs']} logs; maps {c3['maps']}; "
        f"dropped {c3['dropped_scenes']}; missing filter tokens {c3['missing_filter_tokens']}: "
        f"**{'PASS' if c3['pass'] else 'FAIL'}**",
        "- C4 timings and bytes: `pass01_meta.json` (per archive: `bytes`, attempts with `sec`, `sec_encode`; "
        "`sec_total`, `bytes_streamed`) and `status.json`.",
    ]
    write_checks_md_job2(small, private, final, extra)
    write_run_meta(a, small)
    return c2, c3


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/kaggle/working" if os.path.isdir("/kaggle/working") else "job2_work")
    ap.add_argument("--private-dir"); ap.add_argument("--small-dir"); ap.add_argument("--scratch")
    ap.add_argument("--drivejepa-dir", required=True); ap.add_argument("--navsim-dir", help="NAVSIM checkout (scene-filter YAML)")
    ap.add_argument("--filter-yaml")
    ap.add_argument("--ckpt", "--checkpoint-path", dest="ckpt",
                    help="path to the released checkpoint on an attached private input (required; never downloaded)")
    ap.add_argument("--meta-dir")
    ap.add_argument("--meta-src", default=META_URL)
    ap.add_argument("--base-url", default="", help="unused when pieces give absolute urls; kept for symmetry")
    ap.add_argument("--arch", default="vit_large")
    ap.add_argument("--session-seconds", type=int, default=9 * 3600)
    ap.add_argument("--reserve-seconds", type=int, default=1800)
    ap.add_argument("--assumed-mb-per-s", type=float, default=30.0,
                    help="conservative streaming speed used to decide whether the next archive still fits in the session")
    ap.add_argument("--plan", default=str(REPO / "evidence/navtest_plan.json"))
    ap.add_argument("--stream-limit-bytes", type=int, default=None,
                    help="hard cap in bytes; default 131338495073. Preferred. The default is this exact integer, not a rounded GB value.")
    ap.add_argument("--stream-limit-gb", type=float, default=None,
                    help="cap in GB (optional). If this and --stream-limit-bytes are omitted, the cap is 131338495073 B (131.338495073 GB). "
                         "The display value 131.338495073 is recognised and enforces that same integer. "
                         "160.8 + 3.72 + 1.076034809 + 1.053366009 + 1.065787129 + 0.792809209 + 131.338495073 + 4.153507771 = 304.000")
    ap.add_argument("--head-mb", type=int, default=500,
                    help="maximum MB read from each Step 0 test-shard head; reading stops earlier once every target image of the first 32 complete F0/L0/R0 frames in pickle order has been stored")
    ap.add_argument("--expected-scenes", type=int, default=EXPECTED_NAVTEST_SCENES)
    ap.add_argument("--allow-cpu", action="store_true"); ap.add_argument("--min-free-gb", type=float, default=15.0)
    ap.add_argument("--min-scratch-gb", type=float, default=60.0)
    ap.add_argument("--max-attempts", type=int, default=3, help="attempts per archive before stopping with truncated_stream")
    ap.add_argument("--retry-wait", type=float, default=10.0); ap.add_argument("--no-internet-check", action="store_true")
    ap.add_argument("--ckpt-sha256", default=CKPT_SHA256)
    ap.add_argument("--resume-from", help="output folder of a *finished* earlier run, mounted as input; not used to restart an incomplete pass")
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
    filt = Path(a.filter_yaml or Path(a.navsim_dir) / "navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml")
    meta_dir = Path(a.meta_dir or scratch / "meta/test")
    stream_limit = resolve_stream_limit_bytes(getattr(a, 'stream_limit_gb', None), getattr(a, 'stream_limit_bytes', None))
    plan = json.load(open(a.plan))
    done = json.load(open(small / "status.json")).get("phases_done", []) if (small / "status.json").exists() else []

    def stop(final, msg, rc):
        write_status(small, final=final, phases_done=done); log("STOP:", msg)
        write_stop_outputs_job2(a, small, private, final, log)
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

    # ---- filter YAML pin
    raw_yaml = filt.read_bytes()
    yaml_sha = hashlib.sha256(raw_yaml).hexdigest()
    want_sha = plan.get("navtest_yaml_sha256")
    if want_sha and yaml_sha != want_sha:
        return stop("stopped:filter_hash", f"navtest.yaml SHA-256 {yaml_sha} != plan {want_sha}", 2)

    # ---- B. checkpoint (attached only; SHA-256 checked before Step 0; never downloaded)
    ckpt, ckpt_err = accept_attached_checkpoint(a.ckpt, a.ckpt_sha256, small)
    if ckpt_err:
        got = (small / "ckpt_sha256.txt").read_text().strip() if (small / "ckpt_sha256.txt").exists() else ""
        msg = f"checkpoint SHA-256 does not match CHECKSUMS.md ({got})" if ckpt_err == "stopped:ckpt_hash" else "checkpoint path missing or not a file (the job does not download it)"
        return stop(ckpt_err, msg, 2)
    log(f"checkpoint attached {ckpt} (SHA-256 matches CHECKSUMS.md)")

    # ---- C. metadata (size and SHA-256 of the whole stream, then keep navtest pickles and Step 0 head-log pickles)
    if not (meta_dir.exists() and len(list(meta_dir.glob("*.pkl"))) >= 1):
        if streamed + META_BYTES > stream_limit:
            return stop("stopped:stream_limit",
                        f"test metadata {META_BYTES} B would bring the stream over the {stream_limit} byte cap", 1)
        import yaml
        from tools.fetch_navtrain_meta import extract
        from tools.plan_navtest import metadata_keep_logs, step0_head_logs
        navtest_logs = set(yaml.safe_load(open(filt))["log_names"])
        head_logs = step0_head_logs(plan)
        keep = metadata_keep_logs(navtest_logs, plan)
        log("streaming test metadata (keeps navtest logs and Step 0 head-log pickles)")
        if a.meta_src.startswith(("http", "file:")):
            ms = curl_stream(a.meta_src)
            hashed = HashingReader(ms)
            try:
                res = extract(hashed, keep, meta_dir)
                minfo = ms.finish(strict=False)
            except Exception as e:
                ms.close()
                return stop("stopped:metadata_download", f"metadata stream failed: {type(e).__name__}: {e}", 2)
            finally:
                ms.close()
            if minfo["returncode"] != 0:
                return stop("stopped:metadata_download",
                            f"metadata stream ended with curl exit {minfo['returncode']}: {minfo['stderr'].strip()[-200:]}", 2)
            streamed += minfo["bytes"]
            if int(minfo["bytes"]) != META_BYTES:
                return stop("stopped:metadata_size", f"metadata bytes {minfo['bytes']} != {META_BYTES}", 2)
            if hashed.sha256() != META_SHA256:
                return stop("stopped:metadata_hash", f"metadata SHA-256 {hashed.sha256()} != {META_SHA256}", 2)
        else:
            with open(a.meta_src, "rb") as f:
                hashed = HashingReader(f)
                res = extract(hashed, keep, meta_dir)
            streamed += hashed.n
            if hashed.n != META_BYTES or hashed.sha256() != META_SHA256:
                return stop("stopped:metadata_hash", f"local metadata bytes {hashed.n} sha {hashed.sha256()}", 2)
        navtest_missing = [l for l in sorted(navtest_logs) if not (meta_dir / f"{l}.pkl").exists()]
        extra_heads = [l for l in head_logs if l not in navtest_logs]
        extra_kept = [l for l in extra_heads if (meta_dir / f"{l}.pkl").exists()]
        log("metadata", {**res, "navtest_wanted": len(navtest_logs), "navtest_missing": len(navtest_missing),
                         "head_logs": head_logs, "extra_head_pickles_kept": extra_kept})
        # Eval-set completeness is the 136 navtest logs only. A missing Step 0 head pickle is
        # left for item 2 to fail with missing_pickle rather than stopping the metadata stage.
        if navtest_missing:
            return stop("stopped:metadata_incomplete",
                        f"kept {len(navtest_logs) - len(navtest_missing)} of {len(navtest_logs)} navtest pickles", 2)

    # ---- load released model, Step 0 on navtest
    from ic041.released import load_released
    rel = load_released(str(ckpt), a.drivejepa_dir, device, a.arch, a.ckpt_sha256 if a.ckpt_sha256 else None)
    s0p = small / "step0_stats.json"
    if "step0" in done and s0p.exists() and json.load(open(s0p)).get("pass"):
        log("Step 0 already passed (resume)")
    else:
        from tools.step0_checks import run_step0, actual_head_bytes
        log("Step 0")
        head_max = a.head_mb * 1_000_000
        # Do not shrink the 500 MB item-2 window; if a head at that maximum would exceed the cap, stop.
        if streamed + head_max > stream_limit:
            return stop("stopped:stream_limit",
                        f"a Step 0 head of at most {head_max} B would bring the stream over the {stream_limit} byte cap", 1)
        heads = [{"name": p["filename"], "url": p["url"]} for p in plan["pieces"][:2]]
        st = run_step0(rel, a.arch, str(meta_dir), str(filt), a.drivejepa_dir, small, "", 1, head_max,
                       a.expected_scenes, repo_root=str(REPO), archive_heads=heads,
                       report_title="Job 2, Step 0 report (navtest)")
        head_b = actual_head_bytes(st)
        streamed += head_b
        log("Step 0", "PASS" if st["pass"] else "FAIL", f"head_bytes_read={head_b}")
        if streamed > stream_limit:
            return stop("stopped:stream_limit",
                        f"Step 0 heads brought the stream to {streamed} B, over the {stream_limit} byte cap", 1)
        if not st["pass"]:
            return stop("stopped:step0_failed", "see step0_report.md (the 32-archive pass does not start)", 1)
        done.append("step0"); write_status(small, phases_done=done)

    # ---- single pass over the 32 navtest camera archives
    import yaml
    flt = yaml.safe_load(open(filt))
    recs = list(iter_scenes(meta_dir, sorted(flt["log_names"]), flt["tokens"]))
    log(f"navtest: {len(flt['log_names'])} logs, {len(recs)} candidate scenes; {plan['n_pieces']} archives, "
        f"{plan['bytes_archives'] / 1e9:.3f} GB")
    if len(recs) != a.expected_scenes:
        return stop("stopped:scene_count", f"found {len(recs)} navtest scenes, expected {a.expected_scenes}", 1)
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
                return (f"stream_limit ({streamed + bytes_so_far + p['size']} B > {stream_limit} B)")
            if free_gb(scratch) < 5:
                return f"low_scratch ({free_gb(scratch)} GB free in {scratch})"
            return None
        try:
            meta, c1 = run_pass(pieces, recs, rel, private, scratch, small, a.base_url or "",
                                max_attempts=a.max_attempts, retry_wait=a.retry_wait,
                                budget_bytes=stream_limit - streamed, should_stop=should_stop, log=log,
                                report="navtest", retry_budget_uses_plan_size=True)
        except TruncatedStream as e:
            streamed += getattr(e, "bytes_total_pass", e.bytes_streamed)
            json.dump({"piece": e.piece, "reason": e.reason, "bytes_streamed": getattr(e, "bytes_total_pass", e.bytes_streamed),
                       "attempts": e.attempts, "note": "N1/N2 were not scored: an archive was not verified"},
                      open(small / "pass01_stream_failure.json", "w"), indent=1, default=str)
            log(f"{e.piece}: {e.reason} after {len(e.attempts)} attempt(s)")
            write_status(small, streamed_gb=round(streamed / 1e9, 1), extraction_stop=e.reason)
            return stop("stopped:" + e.reason, e.reason, 1)
        streamed += meta["bytes_streamed"]
        if meta.get("stopped"):
            json.dump({"reason": meta["stopped"], "n_archives_done": meta["n_archives_done"],
                       "n_archives_planned": meta["n_archives_planned"], "bytes_streamed": meta["bytes_streamed"],
                       "note": "session lost or planned stop: do not restart the pass from the first archive in a new session"},
                      open(small / "pass01_incomplete.json", "w"), indent=1)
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
        stop_reason = "completeness_failed"
    log("extraction stopped:", stop_reason, "scenes", total)
    write_status(small, scenes_total=total, extraction_stop=stop_reason, streamed_gb=round(streamed / 1e9, 1))
    if stop_reason:
        return stop("stopped:" + stop_reason, stop_reason, 1)
    if total != a.expected_scenes:
        return stop("stopped:incomplete_eval_set", f"complete scenes {total} != {a.expected_scenes}; the eval set is not changed", 1)

    try:
        c2, c3 = finalize_job2(a, small, private, recs, dropped, final="complete")
        if not c2.get("pass"):
            return stop("stopped:c2_failed", "C2 token health failed", 1)
        if not c3.get("pass"):
            return stop("stopped:c3_failed", "C3 counts failed", 1)
    except Exception as e:
        return stop("failed:finalize", f"{type(e).__name__}: {e}", 1)
    write_status(small, final="complete")
    bundle(small, private)
    log("DONE; small outputs in", small)
    return 0


if __name__ == "__main__":
    sys.exit(main())
