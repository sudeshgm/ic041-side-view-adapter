import io, tarfile
import numpy as np
from PIL import Image

from ic041.extract import FrameStore, store_history, encode_current, assemble, VIEWS


def _img(val):
    a = np.full((1080, 1920, 3), val, np.uint8)
    b = io.BytesIO(); Image.fromarray(a).save(b, format="JPEG", quality=100); return b.getvalue()


def _tgz(tmp_path, name, top, files):
    p = tmp_path / name
    with tarfile.open(p, "w:gz") as tf:
        for path, val in files.items():
            data = _img(val); ti = tarfile.TarInfo(f"{top}/{path}"); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
    return p


def _rec(i, log="logA"):
    r = {"token": f"t{i}", "log_name": log}
    for v in VIEWS:
        r[f"path_{v}"] = f"{log}/CAM_{v}/cur{i}.jpg"; r[f"path_{v}_prev"] = f"{log}/CAM_{v}/prev{i}.jpg"
    return r


def test_pair_pipeline_with_fake_encoder(tmp_path):
    recs = [_rec(0), _rec(1), _rec(2)]  # scene 2 has no history frame in the archive -> dropped, not guessed
    hist, cur = {}, {}
    for i in (0, 1):
        for v in VIEWS:
            hist[f"logA/CAM_{v}/prev{i}.jpg"] = 10 + 40 * i + 5 * VIEWS.index(v)
    for i in (0, 1, 2):
        for v in VIEWS:
            cur[f"logA/CAM_{v}/cur{i}.jpg"] = 200 - 40 * i
    cur["logA/CAM_B0/cur0.jpg"] = 1  # unneeded camera
    hp = _tgz(tmp_path, "h.tgz", "navtrain_history_4", hist); cp = _tgz(tmp_path, "c.tgz", "navtrain_current_4", cur)
    store = FrameStore(str(tmp_path / "store.u8"))
    with open(hp, "rb") as f:
        inv_h = store_history(f, recs, store)
    assert inv_h["n_prev_stored"] == 6 and inv_h["n_prev_needed"] == 9

    calls = []
    def fake_encode(clips):  # (B, 3, 2, 256, 512) -> (B, 128, 256); encode mean(prev), mean(cur) so we can verify pairing
        calls.append(len(clips))
        out = np.zeros((len(clips), 128, 256), np.float32)
        out[:, :, 0] = clips[:, :, 0].mean((1, 2, 3))[:, None] * 255   # previous frame level
        out[:, :, 1] = clips[:, :, 1].mean((1, 2, 3))[:, None] * 255   # current frame level
        return out
    with open(cp, "rb") as f:
        toks, inv_c = encode_current(f, recs, store, fake_encode, batch=4)
    idx, arr = assemble(recs, toks)
    assert idx == [0, 1] and arr.shape == (2, 3, 128, 256) and arr.dtype == np.float16
    assert max(calls) <= 4 and sum(calls) == 6
    for k, i in enumerate(idx):
        for v in range(3):
            assert abs(float(arr[k, v, 0, 0]) - (10 + 40 * i + 5 * v)) < 1.5   # previous frame of the same scene/view
            assert abs(float(arr[k, v, 0, 1]) - (200 - 40 * i)) < 1.5          # current frame
    store.close()
