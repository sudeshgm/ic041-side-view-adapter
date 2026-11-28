#!/usr/bin/env python3
"""Job 1 orchestrator (notebook entry point): environment report, checkpoint, metadata, Step 0, resumable per-pair extraction,
manifests, checks C1-C3, small outputs. Re-running the same command resumes: finished pairs and finished phases are skipped.

Per-scene features go to --private-dir (never copied anywhere); small outputs go to --small-dir and are bundled in
small_outputs.tar.gz. See gpu_jobs/extract_features_train.md for the notebook recipe and the list of returned files.
"""
import argparse, csv, glob, hashlib, json, os, subprocess, sys, tarfile, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from ic041.envinfo import env_report
from ic041.data import file_sha256, load_shards
from ic041.scene_meta import iter_scenes
from ic041.released import CKPT_SHA256
from tools.extract_features import run_pair, curl_stream, HF

CKPT_URL = "https://huggingface.co/datasets/LinhanWang/Drive-JEPA/resolve/main/drive_jepa_perception_free_agent_vitl.ckpt"
META_URL = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_trainval.tgz"
METADATA_BYTES = 7_052_210_642
STREAM_LIMIT_BYTES = 100 * 10**9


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


def pair_bytes(tree_json: Path, pair: int) -> int:
    d = json.load(open(tree_json))
    return sum(x["size"] for x in d if x["path"] in (f"navsim/navtrain_current_{pair}.tgz", f"navsim/navtrain_history_{pair}.tgz"))


def write_status(small: Path, **kw):
    p = small / "status.json"
    cur = json.load(open(p)) if p.exists() else {}
    cur.update(kw, updated_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
    json.dump(cur, open(p, "w"), indent=1)
    (small / "status.txt").write_text(" ".join(f"{k}={v}" for k, v in cur.items() if not isinstance(v, (dict, list))) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/kaggle/working" if os.path.isdir("/kaggle/working") else "job1_work")
    ap.add_argument("--private-dir"); ap.add_argument("--small-dir"); ap.add_argument("--scratch")
    ap.add_argument("--drivejepa-dir", required=True); ap.add_argument("--navsim-dir", help="NAVSIM checkout (scene-filter YAML)")
    ap.add_argument("--filter-yaml"); ap.add_argument("--ckpt"); ap.add_argument("--meta-dir")
    ap.add_argument("--meta-src", default=META_URL); ap.add_argument("--ckpt-url", default=CKPT_URL)
    ap.add_argument("--base-url", default=HF); ap.add_argument("--arch", default="vit_large")
    ap.add_argument("--session-seconds", type=int, default=9 * 3600, help="limit shown by the notebook page (conservative default 9 h)")
    ap.add_argument("--reserve-seconds", type=int, default=1800); ap.add_argument("--first-pair-estimate", type=int, default=3000)
    ap.add_argument("--target-scenes", type=int, default=24000); ap.add_argument("--max-pairs", type=int, default=12)
    ap.add_argument("--head-mb", type=int, default=300); ap.add_argument("--expected-scenes", type=int, default=103_288)
    ap.add_argument("--allow-cpu", action="store_true"); ap.add_argument("--min-free-gb", type=float, default=15.0); ap.add_argument("--no-internet-check", action="store_true")
    ap.add_argument("--ckpt-sha256", default=CKPT_SHA256); ap.add_argument("--train-n", type=int, default=20000); ap.add_argument("--val-n", type=int, default=2000)
    ap.add_argument("--resume-from", help="output folder of an earlier run (e.g. a previous notebook version mounted as input): copies its private/ and small/ files that are missing here")
    ap.add_argument("--skip-step0-archives", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    t_start = time.time()
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    private = Path(a.private_dir or work / "private"); small = Path(a.small_dir or work / "small")
    scratch = Path(a.scratch or ("/kaggle/temp/ic041_scratch" if os.path.isdir("/kaggle/temp") else work / "scratch"))
    for d in (private, small, scratch):
        d.mkdir(parents=True, exist_ok=True)
    log = Log(small / "log.txt")
    if a.resume_from:
        n_copied = import_previous(Path(a.resume_from), private, small)
        log(f"resume: copied {n_copied} files from {a.resume_from}")
    write_status(small, final="running")
    filt = Path(a.filter_yaml or Path(a.navsim_dir) / "navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml")
    meta_dir = Path(a.meta_dir or work / "meta/trainval"); ckpt = Path(a.ckpt or work / "drive_jepa_perception_free_agent_vitl.ckpt")
    done = json.load(open(small / "status.json")).get("phases_done", []) if (small / "status.json").exists() else []

    # ---- A. environment
    rep = env_report(check_internet=not a.no_internet_check, session_seconds=a.session_seconds,
                     disk_paths=(str(work), "/kaggle/working", "/kaggle/temp", "/tmp"))
    json.dump(rep, open(small / "env_report.json", "w"), indent=1)
    log("ENV", json.dumps({k: rep[k] for k in ("gpu", "disk", "memory", "internet_ok") if k in rep}))
    if not a.no_internet_check and not rep.get("internet_ok"):
        write_status(small, final="stopped:no_internet"); log("STOP: internet is off or a host is unreachable"); return 2
    device = "cuda" if rep["gpu"].get("cuda_available") else "cpu"
    if device == "cpu" and not a.allow_cpu:
        write_status(small, final="stopped:no_gpu"); log("STOP: no GPU visible"); return 2
    free = min([v["free_gb"] for v in rep["disk"].values()] or [0])
    if free < a.min_free_gb:
        write_status(small, final="stopped:low_disk"); log(f"STOP: only {free} GB free (< {a.min_free_gb})"); return 2
    log(f"device={device} session_seconds={a.session_seconds} min_free_disk_gb={free}")

    # ---- B. checkpoint
    if not ckpt.exists():
        log("downloading checkpoint")
        subprocess.run(["curl", "-sSL", "-C", "-", "--connect-timeout", "30", "--retry", "3", "-o", str(ckpt), a.ckpt_url], check=True)
    if a.ckpt_sha256:
        got = file_sha256(str(ckpt))
        (small / "ckpt_sha256.txt").write_text(f"{got}  {ckpt.name}\n")
        if got != a.ckpt_sha256:
            write_status(small, final="stopped:ckpt_hash"); log("STOP: checkpoint hash differs", got); return 2

    # ---- C. metadata
    if not (meta_dir.exists() and len(list(meta_dir.glob("*.pkl"))) >= 1):
        import yaml
        from tools.fetch_navtrain_meta import extract
        keep = set(yaml.safe_load(open(filt))["log_names"])
        log("streaming trainval metadata (keeps navtrain logs only)")
        if a.meta_src.startswith(("http", "file:")):
            res = extract(curl_stream(a.meta_src), keep, meta_dir)
        else:
            with open(a.meta_src, "rb") as f:
                res = extract(f, keep, meta_dir)
        log("metadata", res)
        if res["pickles_kept"] != res["logs_wanted"]:
            write_status(small, final="stopped:metadata_incomplete"); return 2
    streamed = METADATA_BYTES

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
            write_status(small, final="stopped:step0_failed", phases_done=done); log("STOP: see small/step0_report.md"); bundle(small, private); return 1
        done.append("step0"); write_status(small, phases_done=done)

    # ---- pairs
    import yaml
    flt = yaml.safe_load(open(filt))
    recs_all = list(iter_scenes(meta_dir, flt["log_names"], flt["tokens"]))
    tree = REPO / "evidence/hf_navsim_tree.json"
    total, durations, dropped = 0, [], {}
    for p in sorted(private.glob("pair*_meta.json")):
        m = json.load(open(p)); total += m["n_scenes"]; durations.append(m["sec_total"]); dropped[m["pair"]] = m["n_dropped_missing_frames"]
        streamed += pair_bytes(tree, m["pair"]) if tree.exists() and a.base_url == HF else 0
    stop_reason = None
    for n in range(1, a.max_pairs + 1):
        if total >= a.target_scenes:
            stop_reason = "target_reached"; break
        if (private / f"pair{n:02d}_meta.json").exists():
            continue
        est = max(durations) * 1.25 if durations else a.first_pair_estimate
        left = a.session_seconds - (time.time() - t_start)
        if left < est + a.reserve_seconds:
            stop_reason = f"time (left {left:.0f}s < estimate {est:.0f}s + reserve)"; break
        nb = pair_bytes(tree, n) if tree.exists() and a.base_url == HF else 0
        if streamed + nb > STREAM_LIMIT_BYTES:
            stop_reason = f"stream_limit ({(streamed + nb) / 1e9:.1f} GB > 100 GB)"; break
        log(f"pair {n}: start (est {est:.0f}s, left {left:.0f}s)")
        meta, c1 = run_pair(n, recs_all, rel, private, scratch, a.base_url)
        streamed += nb; total += meta["n_scenes"]; durations.append(meta["sec_total"]); dropped[n] = meta["n_dropped_missing_frames"]
        log(f"pair {n}: scenes={meta['n_scenes']} dropped={meta['n_dropped_missing_frames']} pairing={meta['pairing']} sec={meta['sec_total']:.0f}")
        write_status(small, last_pair=n, scenes_total=total, streamed_gb=round(streamed / 1e9, 1), phases_done=done)
        if c1 is not None and not (small / "c1.json").exists():
            run_c1(rel, a, c1, small, private)
        c1r = json.load(open(small / "c1.json")) if (small / "c1.json").exists() else None
        if meta["nonfinite_tokens"] > 0:
            stop_reason = f"nonfinite_tokens_at_pair_{n}"; break
        if c1r is not None and not c1r.get("pass"):
            stop_reason = "c1_failed"; break
        if not meta["pairing"]["pass"]:
            stop_reason = f"pairing_failed_at_pair_{n}"; break
    else:
        stop_reason = stop_reason or "max_pairs"
    log("extraction stopped:", stop_reason, "scenes", total)
    write_status(small, scenes_total=total, extraction_stop=stop_reason, streamed_gb=round(streamed / 1e9, 1))
    if stop_reason and stop_reason.startswith(("pairing_failed", "nonfinite", "c1_failed")):
        write_status(small, final="stopped:" + stop_reason); bundle(small, private); return 1
    if total == 0:
        write_status(small, final="stopped:no_scenes"); bundle(small, private); return 1

    # ---- manifests, shards, checks
    finalize(a, small, private, meta_dir, filt, dropped, recs_all)
    write_status(small, final="complete" if not (stop_reason or "").startswith("time") else f"partial:{stop_reason}")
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


def finalize(a, small, private, meta_dir, filt, dropped, recs_all):
    from tools.build_train_manifest import build, write_csv, counts
    paths = set()
    for p in sorted(private.glob("pair*_paths.txt")):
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
    data = load_shards(str(private / "pair*_[0-9][0-9].npz"))
    sums = []
    for nm, rs in (("train", train), ("val", val)):
        toks = [r["token"] for r in rs]
        d = select_by_tokens(data, toks)
        for fn in write_shards(d, str(private / nm)):
            sums.append(f"{file_sha256(fn)}  {Path(fn).name}")
        if nm == "train":
            from ic041.checks import c2_token_health
            c2 = c2_token_health(d["tokens"]); json.dump(c2, open(small / "c2.json", "w"), indent=1)
    for p in sorted(private.glob("pair*_[0-9][0-9].npz")):
        sums.append(f"{file_sha256(str(p))}  {p.name}")
    (small / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    from ic041.checks import c3_counts
    c3 = c3_counts(train, val, dropped); json.dump(c3, open(small / "c3.json", "w"), indent=1)
    c1 = json.load(open(small / "c1.json")) if (small / "c1.json").exists() else {"pass": False, "error": "C1 not run"}
    c2 = json.load(open(small / "c2.json"))
    lines = ["# Job 1 checks", "",
             f"- C1 end to end vs cached (max |x|,|y| difference {c1.get('max_abs_diff_xy_m')} m, tolerance 0.01 m): **{'PASS' if c1.get('pass') else 'FAIL'}**",
             f"- C2 token health (criteria S0-S5 on training tokens, {c2['n_scenes']} scenes): **{'PASS' if c2['pass'] else 'FAIL'}**; criteria {c2['criteria']}",
             f"- C3 counts: train {c3['train']['scenes']} scenes / {c3['train']['logs']} logs; val {c3['val']['scenes']} scenes / {c3['val']['logs']} logs; "
             f"train-val log overlap {c3['train_val_log_overlap']}; dropped per pair {c3['dropped_scenes_per_pair']}",
             "- C4 timings: `pairNN_meta.json` (`sec_history`, `sec_total`) and `status.json`."]
    (small / "checks.md").write_text("\n".join(lines) + "\n")
    meta = {"checkpoint_sha256": a.ckpt_sha256, "args": {k: v for k, v in vars(a).items()}, "packages": pkg_versions(),
            "git": {"ic041_repo": git_head(REPO), "drive_jepa": git_head(Path(a.drivejepa_dir)), "navsim": git_head(Path(a.navsim_dir)) if a.navsim_dir else None}}
    json.dump(meta, open(small / "run_meta.json", "w"), indent=1, default=str)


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
    files += sorted(p for p in private.glob("pair*_meta.json"))
    tgz = small / "small_outputs.tar.gz"
    with tarfile.open(tgz, "w:gz") as tf:
        for p in files:
            tf.add(p, arcname=p.name)
    size = tgz.stat().st_size
    assert size < 20 * 1024 * 1024, f"small bundle too large: {size}"
    return tgz


if __name__ == "__main__":
    sys.exit(main())
