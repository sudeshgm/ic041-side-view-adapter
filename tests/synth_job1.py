"""Synthetic stand-ins for the job-1 tests: tiny released checkpoint, per-log metadata pickles, camera archives."""
import io, os, pickle, sys, tarfile
from pathlib import Path
import numpy as np
import torch
import yaml
from PIL import Image

from ic041.planner import PlannerCore
from ic041.released import build_encoder
from test_scene_meta import _frame

DJ = os.environ.get("IC041_DRIVEJEPA_DIR", "/workspace/ic041_work/Drive-JEPA")
CAMS = ("CAM_F0", "CAM_L0", "CAM_R0")


def have_drivejepa():
    if not (Path(DJ) / "navsim_v1/vjepa2").exists():
        return False
    try:
        from ic041.upstream import vision_transformer
        vision_transformer(DJ)
        return True
    except Exception:
        return False


def make_ckpt(path, seed=0):
    torch.manual_seed(seed)
    enc = build_encoder(DJ, "tiny")
    sd = {"agent._model.image_encoder." + k: v for k, v in enc.state_dict().items()}
    sd["agent._model.image_fc.weight"] = torch.randn(256, 64) * 0.2
    sd["agent._model.image_fc.bias"] = torch.zeros(256)
    for k, v in PlannerCore().state_dict().items():
        sd["agent._model." + k] = v
    torch.save({"state_dict": sd}, path)


def jpg(seed):
    rng = np.random.default_rng(seed)
    a = np.kron(rng.random((9, 16, 3)) * 255, np.ones((120, 120, 1))).astype(np.uint8)
    b = io.BytesIO(); Image.fromarray(a).save(b, format="JPEG", quality=90); return b.getvalue()


def make_world(root: Path, n_logs=12, n_frames=20, shuffle_archive_order=False):
    """Metadata pickles + filter yaml + history_1/current_1 tgz in ``root``. Returns dict of paths and expected scene count."""
    meta = root / "meta_src"; meta.mkdir(parents=True)
    logs, toks, hist, cur = [], [], {}, {}
    for L in range(n_logs):
        log = f"log{L}"; logs.append(log); frames = []
        for i in range(n_frames):
            f = _frame(i, 2.0 * i, 0.0, 0.0); f["token"] = f"{log}_{i}"; f["log_name"] = log; f["map_location"] = f"map{L % 2}"
            f["cams"] = {c: {"data_path": f"{log}/{c}/{i}.jpg"} for c in CAMS}
            frames.append(f)
        pickle.dump(frames, open(meta / f"{log}.pkl", "wb"))
        for i in range(3, n_frames - 10):
            toks.append(f"{log}_{i}")
            for c in CAMS:
                cur[f"{log}/{c}/{i}.jpg"] = hash((log, c, i)) % 10_000
                hist[f"{log}/{c}/{i - 1}.jpg"] = hash((log, c, i - 1)) % 10_000
    flt = root / "navtrain.yaml"; yaml.safe_dump({"log_names": logs, "tokens": toks}, open(flt, "w"))
    def tgz(name, top, files):
        p = root / name
        items = list(files.items())
        if shuffle_archive_order:
            items = items[::-1]
        with tarfile.open(p, "w:gz") as tf:
            for rp, seed in items:
                data = jpg(seed); ti = tarfile.TarInfo(f"{top}/{rp}"); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
        return p
    tgz("navtrain_history_1.tgz", "navtrain_history_1", hist); tgz("navtrain_current_1.tgz", "navtrain_current_1", cur)
    # the metadata tarball that the job streams (pickles under an arbitrary prefix, plus an unwanted one)
    with tarfile.open(root / "meta.tgz", "w:gz") as tf:
        for log in logs + ["not_navtrain"]:
            p = meta / f"{log}.pkl" if log != "not_navtrain" else meta / "log0.pkl"
            ti = tarfile.TarInfo(f"openscene-v1.1/meta_datas/trainval/{log}.pkl"); data = p.read_bytes(); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
    return {"root": root, "meta_src": meta, "filter": flt, "n_scenes": len(toks), "base_url": f"file://{root}", "meta_tgz": root / "meta.tgz"}
