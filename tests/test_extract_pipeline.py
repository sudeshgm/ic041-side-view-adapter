import io, tarfile
import numpy as np
from PIL import Image

from ic041.archive import scan
from ic041.extract import FrameStore, WindowEngine, VIEWS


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


def _fake_encode(clips):  # (B, 3, 2, 256, 512) -> (B, 128, 256); encodes mean(prev), mean(cur) so pairing can be verified
    out = np.zeros((len(clips), 128, 256), np.float32)
    out[:, :, 0] = clips[:, :, 0].mean((1, 2, 3))[:, None] * 255   # previous frame level
    out[:, :, 1] = clips[:, :, 1].mean((1, 2, 3))[:, None] * 255   # current frame level
    return out


def test_engine_matches_current_and_previous_frames_from_different_archives(tmp_path):
    recs = [_rec(0), _rec(1), _rec(2)]  # scene 2 has no previous frame in any archive -> not encoded, not guessed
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
    tokens = np.zeros((3, 3, 128, 256), np.float16); done = np.zeros((3, 3), bool)
    calls = []
    eng = WindowEngine(recs, store, lambda c: (calls.append(len(c)), _fake_encode(c))[1], tokens, done, batch=4)
    assert len(eng.needed) == 18
    # current archive first: nothing can be encoded yet (previous frames are in the other archive)
    with open(cp, "rb") as f:
        inv = scan(f, eng.needed, eng.handler)
    assert inv["hits"] == 9 and eng.encode_ready() == 0          # staged frames are invisible until commit...
    store.commit()
    assert eng.encode_ready() == 0 and not done.any()            # ...and then still nothing: previous frames missing
    with open(hp, "rb") as f:
        scan(f, eng.needed, eng.handler)
    store.commit()
    assert eng.encode_ready() == 6 and max(calls) <= 4 and sum(calls) == 6
    assert list(eng.complete_mask()) == [True, True, False]
    assert eng.missing_summary()["missing_previous_frames"] == 3
    for i in (0, 1):
        for v in range(3):
            assert abs(float(tokens[i, v, 0, 0]) - (10 + 40 * i + 5 * v)) < 1.5   # previous frame of the same scene/view
            assert abs(float(tokens[i, v, 0, 1]) - (200 - 40 * i)) < 1.5          # current frame
    store.close()


def test_frame_store_rollback_commit_and_resume(tmp_path):
    st = FrameStore(str(tmp_path / "s.u8"))
    a = np.full(FrameStore.SHAPE, 7, np.uint8); b = np.full(FrameStore.SHAPE, 9, np.uint8)
    assert st.put("a", a) and not st.put("a", a) and not st.has("a")
    st.commit(); assert st.has("a") and not st.put("a", b)
    st.put("b", b); assert st.rollback() == 1 and not st.has("b")
    st.put("b", b); st.commit(); st.save_index(); st.put("c", a)           # "c" is staged only: lost on resume
    st.close()
    st2 = FrameStore(str(tmp_path / "s.u8"), resume=True)
    assert sorted(st2.index) == ["a", "b"] and st2.get("a")[0, 0, 0] == 7 and st2.get("b")[0, 0, 0] == 9
    st2.put("c", b); st2.commit(); assert st2.get("c")[0, 0, 0] == 9
    st2.close()
