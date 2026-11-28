"""Synthetic stand-ins for the job-1 tests: tiny released checkpoint, per-log metadata pickles, camera archives."""
import hashlib, io, os, pickle, sys, tarfile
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


def _h(log, c, i):
    import zlib
    return format(zlib.crc32(f"{log}|{c}|{i}".encode()), "08x") + format(zlib.crc32(f"{i}|{c}|{log}".encode()), "08x")


# Unaligned layout (mirrors the real dataset's structure at small scale): 12 sorted logs, per type 2 runs x 2 archives.
#   current: cur_1 = logs 0-2 (+ log 3 frames idx <= 6: a log split across two archives), cur_2 = rest of log 3 and logs 4-5,
#            cur_3 = logs 6-8, cur_4 = logs 9-11            (run 1 = cur_1, cur_2; run 2 = cur_3, cur_4)
#   history: hist_1 = logs 0-2, hist_2 = logs 6-8, hist_3 = logs 3-5, hist_4 = logs 9-11   (run 1 = hist_1, hist_2; run 2 = hist_3, hist_4)
# so current_n and history_n are NOT log-aligned (cur_2 pairs with hist_3, cur_3 with hist_2). Scenes are frames 3..9 of each log;
# the current archive holds frame i of every scene (3..9), the history archive only frame 2, so the previous frame of scenes 4..9 is
# a current-archive frame (earlier or later in the member order, which is hash-scrambled), that of scene 3 is in a history archive.
PER_RUN = 2


def cur_archive(L, i):
    return 1 if L <= 2 else (1 if (L == 3 and i <= 6) else 2) if L <= 5 else 3 if L <= 8 else 4


def hist_archive(L):
    return 1 if L <= 2 else 3 if L <= 5 else 2 if L <= 8 else 4


def make_world(root: Path, n_logs=12, n_frames=20, drop_history_logs=(), windows=((1, 3), (3, 8))):
    """Metadata pickles + filter yaml + 4 current and 4 history tgz in ``root``, layout/plan JSON for them.
    Returns dict of paths and expected counts."""
    import json
    from ic041.windows import load_layout
    meta = root / "meta_src"; meta.mkdir(parents=True)
    logs, toks = [], []
    cur = {n: {} for n in range(1, 5)}; hist = {n: {} for n in range(1, 5)}
    for L in range(n_logs):
        log = f"log{L:02d}" + {2: "a", 5: "g", 7: "i"}.get(L, ""); logs.append(log); frames = []   # suffixes make some logs validation logs (sha256 rule)
        for i in range(n_frames):
            f = _frame(i, 2.0 * i, 0.0, 0.0); f["token"] = f"{log}_{i}"; f["log_name"] = log; f["map_location"] = f"map{L % 2}"
            f["cams"] = {c: {"data_path": f"{log}/{c}/{_h(log, c, i)}.jpg"} for c in CAMS}
            frames.append(f)
        pickle.dump(frames, open(meta / f"{log}.pkl", "wb"))
        for i in range(3, n_frames - 10):
            toks.append(f"{log}_{i}")
            for c in CAMS:
                cur[cur_archive(L, i)][f"{log}/{c}/{_h(log, c, i)}.jpg"] = hash((log, c, i)) % 10_000
        if L not in drop_history_logs:
            for c in CAMS:
                hist[hist_archive(L)][f"{log}/{c}/{_h(log, c, 2)}.jpg"] = hash((log, c, 2)) % 10_000
    flt = root / "navtrain.yaml"; yaml.safe_dump({"log_names": logs, "tokens": toks}, open(flt, "w"))
    def tgz(name, top, files):
        p = root / name
        with tarfile.open(p, "w:gz") as tf:
            for rp, seed in sorted(files.items()):          # sorted by log, camera, hash: a log's frames come in scrambled time order
                data = jpg(seed); ti = tarfile.TarInfo(f"{top}/{rp}"); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
        return p
    firsts, tree = [], []
    for kind, d in (("current", cur), ("history", hist)):
        for n in range(1, 5):
            name = f"navtrain_{kind}_{n}.tgz"
            p = tgz(name, f"navtrain_{kind}_{n}", d[n])
            first = sorted(d[n])[0].split("/")[0] if d[n] else "zzz"
            firsts.append({"file": name, "first_log": first, "top_dir": f"navtrain_{kind}_{n}", "source": "hf", "range_bytes": 0})
            tree.append({"type": "file", "path": f"navsim/{name}", "size": p.stat().st_size,
                         "lfs": {"oid": hashlib.sha256(p.read_bytes()).hexdigest()}})
    json.dump({"archives": firsts}, open(root / "first_logs.json", "w")); json.dump(tree, open(root / "tree.json", "w"))
    layout = load_layout(root / "first_logs.json", root / "tree.json", per_run=PER_RUN, n_expected=8)
    from tools.plan_windows import make_plan
    plan = make_plan(layout, logs, 0, 0, 0, windows=list(windows))
    json.dump(plan, open(root / "plan.json", "w"))
    n_window_scenes = sum(b - a for a, b in windows) * (n_frames - 10 - 3)
    # the metadata tarball that the job streams (pickles under an arbitrary prefix, plus an unwanted one)
    with tarfile.open(root / "meta.tgz", "w:gz") as tf:
        for log in logs + ["not_navtrain"]:
            p = meta / f"{log}.pkl" if log != "not_navtrain" else meta / "log00.pkl"
            ti = tarfile.TarInfo(f"openscene-v1.1/meta_datas/trainval/{log}.pkl"); data = p.read_bytes(); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
    return {"root": root, "meta_src": meta, "filter": flt, "n_scenes": len(toks), "n_window_scenes": n_window_scenes, "base_url": f"file://{root}",
            "meta_tgz": root / "meta.tgz", "plan": root / "plan.json", "layout": layout, "logs": logs, "windows": list(windows)}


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
