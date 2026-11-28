#!/usr/bin/env python3
"""Job 1, per archive pair: stream navtrain (history_n, current_n), encode F0/L0/R0 with the released frozen encoder, write shards.

``run_pair`` is what ``tools/run_job1.py`` calls. It can also be run alone:
  python tools/extract_features.py --pair 4 --meta-dir WORK/meta/trainval --filter-yaml navtrain.yaml \
      --ckpt drive_jepa_perception_free_agent_vitl.ckpt --drivejepa-dir Drive-JEPA --out-dir out --scratch scratch
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ic041.extract import FrameStore, store_history, encode_current, assemble, VIEWS
from ic041.scene_meta import iter_scenes
from ic041.netstream import CurlError, CurlStream, head_info, verify
from ic041.stepchecks import pairing_report

HF = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/navsim"


def curl_stream(url: str, nbytes=None, **kw):
    """Streaming download (``ic041.netstream.CurlStream``: HTTP/1.1, ``--retry-all-errors``, exit-code check in ``finish()``).
    ``nbytes``: only the first bytes (range request)."""
    return CurlStream(url, nbytes, **kw)


class TruncatedStream(RuntimeError):
    """An archive could not be streamed completely and verified within the allowed attempts (or the stream cap)."""

    def __init__(self, pair, attempts, bytes_streamed, reason="truncated_stream"):
        super().__init__(f"pair {pair}: {reason} after {len(attempts)} attempt(s)")
        self.pair, self.attempts, self.bytes_streamed, self.reason = pair, attempts, bytes_streamed, reason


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


def run_pair(pair, recs_all, rel, out: Path, scratch: Path, base_url: str = HF, n_c1: int = 64, max_scenes=None,
             max_attempts: int = 3, retry_wait: float = 10.0, budget_bytes=None, opener=curl_stream, head_fn=head_info):
    """Process one (history_n, current_n) pair. Each archive is verified (byte count == server size, SHA-256 == published
    checksum when the server gives one, curl exit code 0, tar stream not truncated) BEFORE anything is scored. A pair whose
    archives fail verification is retried from the start, at most ``max_attempts`` times, then ``TruncatedStream`` is
    raised. Bytes of every attempt are counted. Returns (meta dict, c1_inputs dict or None)."""
    out.mkdir(parents=True, exist_ok=True); scratch.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    attempts, total_bytes = [], 0
    for attempt in range(1, max_attempts + 1):
        if attempt > 1:
            last = attempts[-1]
            est = last["history"].get("bytes", 0) + last.get("current", {}).get("bytes", 0)
            if budget_bytes is not None and total_bytes + est > budget_bytes:
                raise TruncatedStream(pair, attempts, total_bytes, "stream_limit")
            time.sleep(retry_wait)
        ta = time.time()
        att = {"attempt": attempt}
        attempts.append(att)
        store_path = scratch / f"prev_{pair}.u8"
        store = FrameStore(str(store_path))
        try:
            head, stream, rec = _open(f"{base_url}/navtrain_history_{pair}.tgz", opener, head_fn)
            att["history"] = rec
            if stream is None:
                continue
            try:
                inv_h = store_history(stream, recs_all, store)
            except BaseException:
                stream.close(); raise
            ok_h = _close_and_verify(rec, head, stream, inv_h)
            total_bytes += rec["bytes"]
            if not ok_h:
                continue
            t_hist = time.time() - ta
            logs_h = set(inv_h["logs"])
            recs = [r for r in recs_all if r["log_name"] in logs_h]
            cand_clips = {}

            def hook(i, v, clip):
                if v == 0 and len(cand_clips) < 3 * n_c1:
                    cand_clips[i] = clip

            head, stream, rec = _open(f"{base_url}/navtrain_current_{pair}.tgz", opener, head_fn)
            att["current"] = rec
            if stream is None:
                continue
            try:
                toks, inv_c = encode_current(stream, recs, store, rel.encode, batch=16, clip_hook=hook)
            except BaseException:
                stream.close(); raise
            ok_c = _close_and_verify(rec, head, stream, inv_c)
            total_bytes += rec["bytes"]
            if not ok_c:
                continue
            att["verified"] = True
            break
        finally:
            store.close()
            try:
                os.remove(store_path)  # temporary store of previous frames
            except OSError:
                pass
            att.setdefault("verified", False)
            att["sec"] = time.time() - ta
    else:
        raise TruncatedStream(pair, attempts, total_bytes)
    # Both archives verified: only now is anything scored.
    idx, arr = assemble(recs, toks)
    logs_c = set(inv_c["logs"])
    n_common = sum(1 for r in recs_all if r["log_name"] in logs_c and r["log_name"] in logs_h)
    pairing = pairing_report(sorted(logs_c), sorted(logs_h), len(idx), n_common)
    sel_idx = idx[:max_scenes] if max_scenes else idx
    sel = [recs[i] for i in sel_idx]; arr = arr[:len(sel)]
    status = np.stack([r["status"] for r in sel]).astype(np.float32) if sel else np.zeros((0, 8), np.float32)
    gt = np.stack([r["future"] for r in sel]).astype(np.float32) if sel else np.zeros((0, 8, 3), np.float32)
    import torch
    dev = next(rel.core.parameters()).device
    with torch.no_grad():
        front = rel.core(torch.from_numpy(arr[:, 0]).float().to(dev), torch.from_numpy(status).to(dev)).cpu().numpy() if len(sel) else np.zeros((0, 8, 3), np.float32)
    for s in range(0, len(sel), 1000):
        sl = slice(s, s + 1000)
        np.savez(out / f"pair{pair:02d}_{s // 1000:02d}.npz", tokens=arr[sl], status=status[sl], gt=gt[sl], front_traj=front[sl],
                 ego_pose=np.stack([r["ego_pose_global"] for r in sel[sl]]), token=np.array([r["token"] for r in sel[sl]]),
                 log_name=np.array([r["log_name"] for r in sel[sl]]), map_location=np.array([r["map_location"] for r in sel[sl]]))
    with open(out / f"pair{pair:02d}_paths.txt", "w") as f:  # metadata paths of complete scenes (for build_train_manifest.py)
        for r in sel:
            f.write("\n".join(r[f"path_{v}{sfx}"] for v in VIEWS for sfx in ("", "_prev")) + "\n")
    nonfinite = int((~np.isfinite(arr)).sum())
    meta = {"pair": pair, "n_scenes": len(sel), "nonfinite_tokens": nonfinite,
            "n_dropped_missing_frames": len(recs) - len(idx), "pairing": pairing,
            "archives_verified": True, "n_attempts": len(attempts), "attempts": attempts, "bytes_streamed": total_bytes,
            "history": {k: v for k, v in inv_h.items() if k not in ("files_per_log", "logs")},
            "current": {k: v for k, v in inv_c.items() if k not in ("files_per_log", "logs")},
            "sec_history": t_hist, "sec_total": time.time() - t0}
    json.dump(meta, open(out / f"pair{pair:02d}_meta.json", "w"), indent=1)
    c1 = None
    if sel:
        have = [(k, i) for k, i in enumerate(sel_idx) if i in cand_clips][:n_c1]
        if have:
            c1 = {"clips": np.stack([cand_clips[i] for _, i in have]), "tokens_f0": np.stack([arr[k, 0] for k, _ in have]),
                  "status": np.stack([status[k] for k, _ in have]), "tokens": [sel[k]["token"] for k, _ in have]}
    return meta, c1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", type=int, required=True)
    ap.add_argument("--meta-dir", required=True); ap.add_argument("--filter-yaml", required=True)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--drivejepa-dir", required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--scratch", default="scratch")
    ap.add_argument("--base-url", default=HF); ap.add_argument("--arch", default="vit_large"); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import yaml
    from ic041.released import load_released, CKPT_SHA256
    flt = yaml.safe_load(open(a.filter_yaml))
    recs = list(iter_scenes(Path(a.meta_dir), flt["log_names"], flt["tokens"]))
    rel = load_released(a.ckpt, a.drivejepa_dir, a.device, a.arch, CKPT_SHA256 if a.arch == "vit_large" else None)
    try:
        meta, _ = run_pair(a.pair, recs, rel, Path(a.out_dir), Path(a.scratch), a.base_url)
    except TruncatedStream as e:
        print("STOP", e.reason, json.dumps(e.attempts, default=str)[:2000]); sys.exit(3)
    print(json.dumps({k: meta[k] for k in ("pair", "n_scenes", "n_dropped_missing_frames", "sec_total")}), meta["pairing"]["pass"])


if __name__ == "__main__":
    main()
