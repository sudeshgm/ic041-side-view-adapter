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


# ---- local HTTP server for the streaming tests -------------------------------------------------------------------
import hashlib, http.server, threading
from contextlib import contextmanager


class Server:
    """Serves files from ``root``. ``cut``: number of the next full-body GETs of each file that end after 40% of the body
    (connection closed before Content-Length is reached); -1 means every GET. Range requests are never cut.
    ``sha_headers``: send X-Linked-Size / X-Linked-ETag (like the Hugging Face Hub)."""
    def __init__(self, root):
        self.root, self.cut, self.sha_headers, self.gets = Path(root), 0, True, {}
        self.url = ""


@contextmanager
def serve(root, cut=0, sha_headers=True):
    S = Server(root); S.cut, S.sha_headers = cut, sha_headers

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass
        def _file(self):
            return S.root / self.path.lstrip("/")
        def _headers(self, code, n, extra=None):
            self.send_response(code); self.send_header("Content-Length", str(n)); self.send_header("Accept-Ranges", "bytes")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
        def _linked(self, data):
            return {"X-Linked-Size": str(len(data)), "X-Linked-ETag": '"' + hashlib.sha256(data).hexdigest() + '"'} if S.sha_headers else {}
        def do_HEAD(self):
            f = self._file()
            if not f.exists():
                self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers(); return
            data = f.read_bytes(); self._headers(200, len(data), self._linked(data))
        def do_GET(self):
            f = self._file()
            if not f.exists():
                self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers(); return
            data = f.read_bytes(); r = self.headers.get("Range")
            if r:
                end = int(r.split("=")[1].split("-")[1]) + 1
                body = data[:end]; self._headers(206, len(body), {"Content-Range": f"bytes 0-{len(body)-1}/{len(data)}"}); self.wfile.write(body); return
            S.gets[f.name] = S.gets.get(f.name, 0) + 1
            cut_now = S.cut == -1 or (S.cut > 0 and S.gets[f.name] <= S.cut)
            self._headers(200, len(data), self._linked(data))
            if cut_now:
                self.wfile.write(data[: int(0.4 * len(data))]); self.wfile.flush(); self.close_connection = True; return
            self.wfile.write(data)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True); t.start()
    S.url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        yield S
    finally:
        srv.shutdown(); srv.server_close()
