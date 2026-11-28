import json, pickle, subprocess, sys
from pathlib import Path
import numpy as np
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build_train_manifest as B
from test_scene_meta import _frame


def _make(tmp_path, n_logs=30, n_frames=40):
    d = tmp_path / "meta"; d.mkdir()
    toks = []
    for L in range(n_logs):
        frames = []
        for i in range(n_frames):
            f = _frame(i, 2.0 * i, 0.0, 0.0); f["token"] = f"L{L}_{i}"; f["log_name"] = f"log{L}"
            f["cams"] = {c: {"data_path": f"log{L}/{c}/{i}.jpg"} for c in ("CAM_F0", "CAM_L0", "CAM_R0")}
            frames.append(f)
        pickle.dump(frames, open(d / f"log{L}.pkl", "wb"))
        toks += [f"L{L}_{i}" for i in range(3, 3 + (n_frames - 13))]
    flt = {"log_names": [f"log{L}" for L in range(n_logs)], "tokens": toks}
    yp = tmp_path / "f.yaml"; yaml.safe_dump(flt, open(yp, "w"))
    return d, yp


def test_manifest_rules(tmp_path):
    d, yp = _make(tmp_path)
    recs, tr, va, n = B.build(d, yp, None, train_n=300, val_n=50)
    assert n == 30 * 27 and len(recs) == n
    assert len(tr) == 300 and 0 < len(va) <= 50
    assert not ({r["log_name"] for r in tr} & {r["log_name"] for r in va})
    assert B.counts(recs, tr, va, n)["train_val_log_overlap"] == 0
    # availability filter drops scenes whose frames are not all present
    avail = {r[k] for r in recs for k in B.FIELDS[6:] if r["log_name"] in {f"log{i}" for i in range(10)}}
    recs2, tr2, va2, _ = B.build(d, yp, avail, train_n=300, val_n=50)
    assert {r["log_name"] for r in recs2} <= {f"log{i}" for i in range(10)} and 0 < len(recs2) < len(recs)
    # deterministic
    _, tr3, _, _ = B.build(d, yp, None, train_n=300, val_n=50)
    assert [r["token"] for r in tr] == [r["token"] for r in tr3]
