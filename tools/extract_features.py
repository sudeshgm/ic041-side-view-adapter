#!/usr/bin/env python3
"""Job 1 driver: stream navtrain archive pairs, encode F0/L0/R0 with the released (frozen) encoder, write shards.

STATUS: the streaming / pairing / shard logic (ic041/extract.py, ic041/archive.py, ic041/preprocess.py) is unit-tested
on CPU. The encoder-construction functions below (``build_released_model``) need the Drive-JEPA environment, a GPU and
the released checkpoint, and have NOT been run yet; Step 0 of the job specification lists the checks that decide whether it is safe to
continue (see gpu_jobs/extract_features_train.md, Step 0).

Typical use (per archive pair n; HF shard layout, https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/navsim/):
  python tools/extract_features.py --pair 4 --meta-dir WORK/meta/trainval --filter-yaml navtrain.yaml \
      --ckpt drive_jepa_perception_free_agent_vitl.ckpt --drivejepa-dir Drive-JEPA --out-dir out
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ic041.extract import FrameStore, store_history, encode_current, assemble, VIEWS
from ic041.scene_meta import iter_scenes
from ic041.data import file_sha256

HF = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/navsim"
CKPT_SHA256 = "982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237"


def curl_stream(url: str):
    """Streaming download as a file object (curl with timeouts and retries); caller closes it."""
    p = subprocess.Popen(["curl", "-sSL", "--connect-timeout", "30", "--retry", "3", "--retry-delay", "5", url],
                         stdout=subprocess.PIPE, bufsize=1 << 20)
    return p.stdout


def build_released_model(ckpt_path: str, drivejepa_dir: str, device: str = "cuda"):
    """Return (encode_fn, planner_core, image_fc) from the released checkpoint WITHOUT the separate 5 GB V-JEPA init file.

    ``init_module`` of the pinned code calls ``torch.load(pretrain_pt_path)`` unconditionally, so the encoder is built with
    the same constructor call (vit_large, input_size=(256, 512), num_frames=2, same kwargs) and then loaded from the released
    checkpoint's ``image_encoder.*`` weights."""
    import torch
    import torch.nn as nn
    sys.path.insert(0, os.path.join(drivejepa_dir, "navsim_v1"))
    import vjepa2.src.models.vision_transformer as vit
    from ic041.planner import PlannerCore, load_released_state_dict

    sd = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    sd = {k.replace("agent.", "", 1): v for k, v in sd.items()}
    enc_kwargs = dict(checkpoint_key="target_encoder", img_temporal_dim_size=None, patch_size=16, tubelet_size=2,
                      uniform_power=True, use_rope=True, use_activation_checkpointing=True)
    enc = vit.vit_large(input_size=(256, 512), num_frames=2, **enc_kwargs)
    enc_sd = {k[len("_model.image_encoder."):]: v for k, v in sd.items() if k.startswith("_model.image_encoder.")}
    msg = enc.load_state_dict(enc_sd, strict=True)
    enc.eval().to(device).half()
    for p in enc.parameters():
        p.requires_grad = False
    image_fc = nn.Linear(1024, 256)
    image_fc.load_state_dict({"weight": sd["_model.image_fc.weight"], "bias": sd["_model.image_fc.bias"]})
    image_fc.eval().to(device)
    core = PlannerCore()
    rep = load_released_state_dict(core, sd)
    assert not rep["missing"] and not rep["unexpected"], rep
    core.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1, 1)

    @torch.no_grad()
    def encode(clips: np.ndarray) -> np.ndarray:  # (B, 3, 2, 256, 512) float32 in [0, 1]
        x = (torch.from_numpy(clips).to(device) - mean) / std
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            f = enc(x.half())  # (B, 512, 1024)
        b = f.shape[0]
        g = f.float().view(b, 16, 32, 1024).permute(0, 3, 1, 2)
        g = torch.nn.functional.avg_pool2d(g, 2).flatten(2).permute(0, 2, 1)  # (B, 128, 1024)
        return image_fc(g).half().cpu().numpy()

    return encode, core, msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", type=int, required=True, help="HF shard index n (navtrain_current_n / navtrain_history_n)")
    ap.add_argument("--meta-dir", required=True); ap.add_argument("--filter-yaml", required=True)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--drivejepa-dir", required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--scratch", default="scratch")
    ap.add_argument("--current-url"); ap.add_argument("--history-url")
    ap.add_argument("--max-scenes", type=int, default=None)
    a = ap.parse_args()
    import torch, yaml
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True); Path(a.scratch).mkdir(parents=True, exist_ok=True)
    assert file_sha256(a.ckpt) == CKPT_SHA256, "checkpoint hash differs"
    flt = yaml.safe_load(open(a.filter_yaml))
    recs = list(iter_scenes(Path(a.meta_dir), flt["log_names"], flt["tokens"]))
    t0 = time.time()
    encode, core, _ = build_released_model(a.ckpt, a.drivejepa_dir)
    store = FrameStore(os.path.join(a.scratch, f"prev_{a.pair}.u8"))
    h_url = a.history_url or f"{HF}/navtrain_history_{a.pair}.tgz"; c_url = a.current_url or f"{HF}/navtrain_current_{a.pair}.tgz"
    inv_h = store_history(curl_stream(h_url), recs, store)
    # restrict to scenes whose previous frames were found, and to logs seen in the history archive
    logs_h = set(inv_h["logs"])
    recs = [r for r in recs if r["log_name"] in logs_h]
    toks, inv_c = encode_current(curl_stream(c_url), recs, store, encode, batch=16)
    idx, arr = assemble(recs, toks)
    sel = [recs[i] for i in idx][: a.max_scenes]; arr = arr[: len(sel)]
    status = np.stack([r["status"] for r in sel]).astype(np.float32); gt = np.stack([r["future"] for r in sel]).astype(np.float32)
    with torch.no_grad():
        front = core(torch.from_numpy(arr[:, 0]).float().to(next(core.parameters()).device),
                     torch.from_numpy(status).to(next(core.parameters()).device)).cpu().numpy()
    for s in range(0, len(sel), 1000):
        sl = slice(s, s + 1000)
        np.savez(out / f"pair{a.pair:02d}_{s // 1000:02d}.npz", tokens=arr[sl], status=status[sl], gt=gt[sl], front_traj=front[sl],
                 ego_pose=np.stack([r["ego_pose_global"] for r in sel[sl]]), token=np.array([r["token"] for r in sel[sl]]),
                 log_name=np.array([r["log_name"] for r in sel[sl]]), map_location=np.array([r["map_location"] for r in sel[sl]]))
    meta = {"pair": a.pair, "n_scenes": len(sel), "history": {k: v for k, v in inv_h.items() if k not in ("files_per_log",)},
            "current": {k: v for k, v in inv_c.items() if k not in ("files_per_log",)}, "sec": time.time() - t0}
    with open(out / f"pair{a.pair:02d}_paths.txt", "w") as f:  # metadata paths of complete scenes, for build_train_manifest.py
        for r in sel:
            f.write("\n".join(r[f"path_{v}{sfx}"] for v in VIEWS for sfx in ("", "_prev")) + "\n")
    meta["n_scenes_dropped_missing_frames"] = len(recs) - len(idx)
    json.dump(meta, open(out / f"pair{a.pair:02d}_meta.json", "w"), indent=1)
    print(json.dumps({k: meta[k] for k in ("pair", "n_scenes", "sec")}))


if __name__ == "__main__":
    main()
