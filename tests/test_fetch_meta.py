import io, pickle, sys, tarfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import fetch_navtrain_meta as F


def test_extract_keeps_only_wanted_logs(tmp_path):
    p = tmp_path / "m.tgz"
    with tarfile.open(p, "w:gz") as tf:
        for name in ("logA", "logB", "logC"):
            data = pickle.dumps([{"x": name}])
            ti = tarfile.TarInfo(f"openscene-v1.1/meta_datas/trainval/{name}.pkl"); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
    with open(p, "rb") as f:
        res = F.extract(f, {"logA", "logC", "logZ"}, tmp_path / "out")
    assert res == {"pickles_seen": 3, "pickles_kept": 2, "logs_wanted": 3}
    assert sorted(x.name for x in (tmp_path / "out").iterdir()) == ["logA.pkl", "logC.pkl"]
    assert pickle.load(open(tmp_path / "out/logA.pkl", "rb")) == [{"x": "logA"}]
