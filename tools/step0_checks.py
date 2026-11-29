#!/usr/bin/env python3
"""Job 1, Step 0: runnable checks with explicit pass/fail criteria (see ic041/stepchecks.py).

Items: 1 encoder, 2 archive layout, 3 metadata, 4 side-crop token statistics ([VERIFY] side crops),
5 preprocessing identity tests, plus the matching criteria (P1, P2) which are evaluated on the log windows by tools/extract_features.py (the Step 0 archive heads, current_1 and history_1, are only a sample for the layout and side-crop checks).
Writes <out>/step0_stats.json and <out>/step0_report.md. Exit code 0 iff every item passes.
"""
import argparse, json, os, random, re, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ic041.archive import scan, scan_until_cameras, BoundedStream
from ic041.preprocess import crop_resize, decode_rgb, to_model_input
from ic041.scene_meta import iter_scenes, load_log
from ic041.stepchecks import pick_consecutive_clips, token_stats

PATH_RE = re.compile(r"^[0-9A-Za-z_.\-]+/CAM_(F0|L0|R0)/[0-9a-f]+\.jpg$")
HF = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/navsim"
EXPECTED_NAVTRAIN_SCENES = 103_288


def item1_encoder(rel, arch):
    import torch
    r = {"arch": arch, "n_encoder_params": rel.n_encoder_params}
    clip = np.random.default_rng(0).random((1, 3, 2, 256, 512)).astype(np.float32)
    with torch.no_grad():
        x = torch.from_numpy(clip).to(rel.device)
        f = rel.encoder32(x)
    r["encoder_output_shape"] = list(f.shape)
    r["finite"] = bool(torch.isfinite(f).all())
    tok = rel.encode(clip)
    r["token_shape"] = list(tok.shape)
    r["token_finite"] = bool(np.isfinite(tok.astype(np.float32)).all())
    r["pass"] = bool(r["finite"] and r["token_finite"] and r["encoder_output_shape"][1] == 512 and r["token_shape"][1:] == [128, 256]
                     and (arch != "vit_large" or r["n_encoder_params"] == 303_885_312))
    r["criteria"] = "encoder loads with strict=True; output [1,512,D] finite; tokens [1,128,256] finite; vit_large has 303,885,312 parameters"
    return r


def item2_archives(base_url, pair, head_bytes, opener, head_fn=None):
    """Scan the first ``head_bytes`` of current_n and history_n. Also reads the server's size for each archive (HEAD), which
    the window pass later uses for its verification. Returns (result, frames {archive: {relpath: bytes}})."""
    from ic041.netstream import head_info
    head_fn = head_fn or head_info
    res, jpgs = {"pair": pair, "head_bytes": head_bytes}, {}
    ok = True
    for name in ("current", "history"):
        got = {}
        def handler(rp, data, got=got):
            if "/CAM_F0/" in rp or "/CAM_L0/" in rp or "/CAM_R0/" in rp:
                got[rp] = data
        url = f"{base_url}/navtrain_{name}_{pair}.tgz"
        stream = opener(url, head_bytes)
        try:
            inv = scan(stream, None, handler)
        finally:
            if hasattr(stream, "close"):
                stream.close()
        try:
            h = head_fn(url)
        except Exception as e:
            h = {"size": None, "sha256": None, "error": str(e)}
        cams = inv["camera_counts"]
        sizes = {}
        for rp, data in list(got.items())[:3]:
            im = decode_rgb(data); sizes[rp.split("/")[1]] = list(im.shape[:2])
        res[name] = {"n_members": inv["n_members"], "logs_seen": inv["logs"][:5], "n_logs_seen": len(inv["logs"]), "camera_counts": cams,
                     "has_F0_L0_R0": all(c in cams for c in ("CAM_F0", "CAM_L0", "CAM_R0")), "image_hw_examples": sizes,
                     "truncated_stream_expected": inv["truncated"], "archive_size_bytes": h.get("size"),
                     "published_sha256_available": h.get("sha256") is not None, "head_error": h.get("error")}
        ok &= res[name]["has_F0_L0_R0"] and all(hw == [1080, 1920] for hw in sizes.values()) and len(sizes) > 0 and h.get("size") is not None
        jpgs[name] = got
    res["pass"] = bool(ok)
    res["criteria"] = "CAM_F0, CAM_L0, CAM_R0 present in both archives; sampled images are 1080x1920; the server reports each archive's size"
    return res, jpgs


NEEDED_HEAD_CAMS = ("CAM_F0", "CAM_L0", "CAM_R0")
KEEP_HEAD_FRAMES_PER_CAMERA = 32


def actual_head_bytes(step0_stats: dict) -> int:
    """Sum of bytes actually read from Step 0 named-archive heads (0 if those fields are absent)."""
    i2 = (step0_stats or {}).get("item2_archives") or {}
    archives = i2.get("archives") or {}
    if archives:
        return sum(int(rec.get("bytes_read") or 0) for rec in archives.values())
    return int(i2.get("bytes_read") or 0)


def item2_named_archives(archives, head_bytes, opener, head_fn=None, needed_cams=NEEDED_HEAD_CAMS,
                         keep_per_camera=KEEP_HEAD_FRAMES_PER_CAMERA):
    """Scan each archive in ``archives`` (list of ``{name, url}``) until ``keep_per_camera`` frames of each of
    CAM_F0, CAM_L0 and CAM_R0 have been stored, or until ``head_bytes`` (the maximum) have been read, whichever
    comes first. Do not stop at the first CAM_R0.

    A clean decode of sampled frames at 1080×1920 and a matching server size are required. If CAM_R0 is not
    seen at the cap, the item fails; the camera counts, first-seen byte offsets and bytes actually read are
    recorded, and the 32-archive pass must not start. If the cap is hit after R0 has been seen but fewer than
    ``keep_per_camera`` frames of some needed camera were stored, the item still passes on the R0-seen / decode
    / size rule and the counts are recorded.
    """
    from ic041.netstream import head_info
    head_fn = head_fn or head_info
    needed_cams = tuple(needed_cams)
    res, jpgs = {"head_bytes_max": head_bytes, "n_archives": len(archives), "archives": {}, "bytes_read": 0}, {}
    ok = True
    for spec in archives:
        name, url = spec["name"], spec["url"]
        kept = {c: 0 for c in needed_cams}
        got = {}
        def handler(rp, data, got=got, kept=kept):
            cam = None
            for part in rp.split("/"):
                if part.startswith("CAM_"):
                    cam = part
                    break
            if cam in kept and kept[cam] < keep_per_camera:
                got[rp] = data
                kept[cam] += 1
        raw = opener(url, head_bytes)
        stream = raw if getattr(raw, "max_bytes", None) == head_bytes else BoundedStream(raw, head_bytes)
        try:
            inv = scan_until_cameras(stream, needed=needed_cams, max_bytes=head_bytes, handler=handler,
                                       min_per_camera=keep_per_camera)
        finally:
            # Close without draining (do not pull the rest of a range once enough frames are stored or the cap is hit).
            if hasattr(stream, "close"):
                stream.close()
            elif hasattr(raw, "close"):
                raw.close()
        try:
            h = head_fn(url)
        except Exception as e:
            h = {"size": None, "sha256": None, "error": str(e)}
        cams = inv["camera_counts"]
        sizes = {}
        for rp, data in got.items():
            cam = next((part for part in rp.split("/") if part.startswith("CAM_")), None)
            if cam in needed_cams and cam not in sizes:
                im = decode_rgb(data)
                sizes[cam] = list(im.shape[:2])
        has_all = all(c in inv.get("first_offset", {}) or cams.get(c, 0) > 0 for c in needed_cams)
        rec = {"n_members": inv["n_members"], "logs_seen": inv["logs"][:5], "n_logs_seen": len(inv["logs"]),
               "camera_counts": cams, "has_F0_L0_R0": bool(has_all),
               "first_offset": {k: int(v) for k, v in (inv.get("first_offset") or {}).items()},
               "bytes_read": int(inv.get("bytes_read") or 0),
               "stopped_reason": inv.get("stopped_reason"),
               "frames_stored": {c: int(kept.get(c, 0)) for c in needed_cams},
               "image_hw_examples": sizes,
               "truncated_stream_expected": inv["truncated"] or inv.get("stopped_reason") != "eof",
               "archive_size_bytes": h.get("size"),
               "published_sha256_available": h.get("sha256") is not None, "head_error": h.get("error")}
        res["archives"][name] = rec
        hw_ok = len(sizes) > 0 and all(hw == [1080, 1920] for hw in sizes.values())
        # If a needed camera was seen, it must have a clean 1080x1920 sample. Missing R0 is a failure, not waived.
        ok &= rec["has_F0_L0_R0"] and hw_ok and h.get("size") is not None
        if rec["has_F0_L0_R0"] and any(c not in sizes for c in needed_cams):
            ok = False
        jpgs[name] = got
    res["bytes_read"] = sum(int(r.get("bytes_read") or 0) for r in res["archives"].values())
    res["pass"] = bool(ok)
    res["criteria"] = ("CAM_F0, CAM_L0 and CAM_R0 all seen in each listed archive head within the byte cap; "
                       "sampled images are 1080x1920; the server reports each archive's size. "
                       "Reading continues until 32 frames of each of CAM_F0, CAM_L0 and CAM_R0 have been stored, "
                       "or until the byte cap, whichever is first; it does not stop at the first CAM_R0. "
                       "If the cap is hit after CAM_R0 has been seen but fewer than 32 frames of some needed "
                       "camera were stored, this item still passes and the counts are recorded. "
                       "If CAM_R0 is not found within the cap, this item fails and the 32-archive pass does not start.")
    return res, jpgs


def item3_metadata(meta_dir, filter_yaml, expected, n_check=20, seed=0):
    import yaml
    flt = yaml.safe_load(open(filter_yaml))
    recs = list(iter_scenes(Path(meta_dir), flt["log_names"], flt["tokens"]))
    rnd = random.Random(seed)
    sample = rnd.sample(recs, min(n_check, len(recs)))
    bad = [r["token"] for r in sample if not all(PATH_RE.match(r[f"path_{v}{s}"]) for v in ("F0", "L0", "R0") for s in ("", "_prev"))]
    res = {"scenes_found": len(recs), "scenes_expected": expected, "logs": len({r["log_name"] for r in recs}),
           "sample_checked": len(sample), "sample_bad_paths": bad}
    res["pass"] = bool(len(recs) == expected and not bad)
    res["criteria"] = "scene count equals the filter's token count; 20 random scenes have well-formed F0/L0/R0 paths at t and t-1"
    return res


def item4_side_crops(rel, meta_dir, jpgs, max_scenes=8):
    """Encode real consecutive (previous, current) clips of F0, L0, R0 taken from the archive heads."""
    frames_bytes = {}
    for name in jpgs:
        for rp, data in jpgs[name].items():
            frames_bytes[rp] = data
    available = set(frames_bytes)
    clips_src, static = [], False
    logs_in_heads = sorted({rp.split("/")[0] for rp in available})
    for log in logs_in_heads:
        pk = Path(meta_dir) / f"{log}.pkl"
        if not pk.exists():
            continue
        frames = load_log(pk)
        for i0, i1 in pick_consecutive_clips(frames, available, max_scenes - len(clips_src)):
            clips_src.append((frames[i0], frames[i1]))
        if len(clips_src) >= max_scenes:
            break
    if len(clips_src) < 6:
        # The two archive heads may cover different logs, so real (t-1, t) pairs can be missing. Fall back to static clips
        # (the same frame at both time steps) for frames whose F0/L0/R0 images are all present; this is recorded in the report.
        static, clips_src = True, []
        for log in logs_in_heads:
            pk = Path(meta_dir) / f"{log}.pkl"
            if not pk.exists():
                continue
            for fr in load_log(pk):
                if all(fr["cams"][c]["data_path"] in available for c in ("CAM_F0", "CAM_L0", "CAM_R0")):
                    clips_src.append((fr, fr))
                if len(clips_src) >= max_scenes:
                    break
            if len(clips_src) >= max_scenes:
                break
    res = {"n_scenes_found": len(clips_src), "static_clip_fallback": static, "logs_used": sorted({c[1]["log_name"] for c in clips_src})}
    if len(clips_src) < 6:
        res.update({"pass": False, "reason": "fewer than 6 frames with F0/L0/R0 in the downloaded archive heads; increase --head-mb",
                    "criteria": "see ic041/stepchecks.py"})
        return res
    toks = []
    for prev, cur in clips_src:
        per_view = []
        for cam in ("CAM_F0", "CAM_L0", "CAM_R0"):
            p = crop_resize(decode_rgb(frames_bytes[prev["cams"][cam]["data_path"]]))
            c = crop_resize(decode_rgb(frames_bytes[cur["cams"][cam]["data_path"]]))
            per_view.append(rel.encode(to_model_input(p, c)[None])[0])
        toks.append(np.stack(per_view))
    st = token_stats(np.stack(toks))
    res.update(st)
    res["criteria_text"] = "S0-S5 in ic041/stepchecks.py (finite; median SD ratio side/front in [0.1,10]; >=90% channels in range; cos(L0,R0)<0.99; scene variation > 1e-3)"
    return res


def item5_preprocessing_tests(repo_root, drivejepa_dir):
    env = dict(os.environ, IC041_DRIVEJEPA_DIR=drivejepa_dir)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_archive_preprocess.py", "-p", "no:cacheprovider"], cwd=repo_root,
                       capture_output=True, text=True, env=env)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()[-300:]
    skipped_upstream = "skipped" in tail
    return {"pass": r.returncode == 0, "summary": tail, "upstream_equality_test_ran": not skipped_upstream,
            "criteria": "tests/test_archive_preprocess.py passes (including equality with the upstream front-only builder)"}


def write_report(out: Path, stats: dict, title: str = "Job 1, Step 0 report"):
    lines = [f"# {title}", "", f"Overall: **{'PASS' if stats['pass'] else 'FAIL'}**", "", "| Item | Result |", "|---|---|"]
    for k in ("item1_encoder", "item2_archives", "item3_metadata", "item4_side_crops", "item5_preprocessing"):
        if k in stats:
            lines.append(f"| {k} | {'PASS' if stats[k].get('pass') else 'FAIL'} |")
    i2 = stats.get("item2_archives", {})
    if i2.get("archives"):
        lines += ["", "## Archive heads (bytes actually read)", "",
                  "| Archive | bytes_read | stopped | F0 offset | L0 offset | R0 offset | cameras |",
                  "|---|---:|---|---:|---:|---:|---|"]
        for name, rec in i2["archives"].items():
            fo = rec.get("first_offset") or {}
            stored = rec.get("frames_stored") or {}
            lines.append(f"| {name} | {rec.get('bytes_read')} | {rec.get('stopped_reason')} | "
                         f"{fo.get('CAM_F0', '')} | {fo.get('CAM_L0', '')} | {fo.get('CAM_R0', '')} | "
                         f"{rec.get('camera_counts')} |")
            if stored:
                lines.append(f"frames stored for {name}: {stored}.")
        lines.append(f"Total head bytes read: {i2.get('bytes_read')}.")
    i4 = stats.get("item4_side_crops", {})
    if "criteria" in i4 and isinstance(i4.get("criteria"), dict):
        lines += ["", "## Side-crop criteria ([VERIFY] side crops)", "", "| Criterion | Pass |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in i4["criteria"].items()]
        lines += ["", f"Scenes: {i4['n_scenes_found']}; median SD ratio L0/F0 {i4['sd_ratio_L0_over_F0_median']:.3f}, R0/F0 {i4['sd_ratio_R0_over_F0_median']:.3f}; "
                  f"cos(L0,R0) {i4['cos_L0_R0_mean_over_scenes']:.4f}; cos(F0,L0) {i4['cos_F0_L0_mean_over_scenes']:.4f}."]
    lines += ["", "```json", json.dumps(stats, indent=1, default=str), "```"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "step0_report.md").write_text("\n".join(lines) + "\n")
    (out / "step0_stats.json").write_text(json.dumps(stats, indent=1, default=str))


def run_step0(rel, arch, meta_dir, filter_yaml, drivejepa_dir, out: Path, base_url=HF, pair=1, head_bytes=300_000_000,
              expected_scenes=EXPECTED_NAVTRAIN_SCENES, opener=None, repo_root=None, archive_heads=None,
              report_title: str = "Job 1, Step 0 report"):
    from tools.extract_features import curl_stream
    opener = opener or curl_stream
    repo_root = repo_root or str(Path(__file__).resolve().parents[1])
    stats = {"time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    stats["item1_encoder"] = item1_encoder(rel, arch)
    stats["item3_metadata"] = item3_metadata(meta_dir, filter_yaml, expected_scenes)
    if archive_heads is not None:
        r2, jpgs = item2_named_archives(archive_heads, head_bytes, opener)
    else:
        r2, jpgs = item2_archives(base_url, pair, head_bytes, opener)
    stats["item2_archives"] = r2
    stats["item4_side_crops"] = item4_side_crops(rel, meta_dir, jpgs)
    stats["item5_preprocessing"] = item5_preprocessing_tests(repo_root, drivejepa_dir)
    stats["pass"] = all(stats[k]["pass"] for k in stats if k.startswith("item"))
    write_report(out, stats, title=report_title)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--drivejepa-dir", required=True)
    ap.add_argument("--meta-dir", required=True); ap.add_argument("--filter-yaml", required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--base-url", default=HF)
    ap.add_argument("--pair", type=int, default=1); ap.add_argument("--head-mb", type=int, default=300)
    ap.add_argument("--arch", default="vit_large"); ap.add_argument("--device", default="cuda")
    ap.add_argument("--expected-scenes", type=int, default=EXPECTED_NAVTRAIN_SCENES)
    a = ap.parse_args()
    from ic041.released import load_released, CKPT_SHA256
    rel = load_released(a.ckpt, a.drivejepa_dir, a.device, a.arch, CKPT_SHA256 if a.arch == "vit_large" else None)
    st = run_step0(rel, a.arch, a.meta_dir, a.filter_yaml, a.drivejepa_dir, Path(a.out_dir), a.base_url, a.pair, a.head_mb * 1_000_000, a.expected_scenes)
    print("STEP0", "PASS" if st["pass"] else "FAIL")
    sys.exit(0 if st["pass"] else 1)


if __name__ == "__main__":
    main()
