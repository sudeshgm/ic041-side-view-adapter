"""CPU tests for the navtest plan, completeness report, and job-2 pass over OpenScene-prefixed archives."""
import hashlib, io, json, tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from ic041.archive import scan, relpath
from ic041.extract import FrameStore, WindowEngine, VIEWS
from ic041.stepchecks import navtest_completeness_report
from tools.plan_navtest import make_plan, JOB1_STREAMED_GB, JOB2_CAP_GB, STUDY_CAP_GB, META_BYTES, CKPT_BYTES

REPO = Path(__file__).resolve().parents[1]


def test_committed_navtest_plan_covers_the_filter_and_fits_the_cap():
    plan = json.loads((REPO / "evidence/navtest_plan.json").read_text())
    assert plan["n_pieces"] == 32 and plan["navtest_logs"] == 136 and plan["navtest_tokens"] == 12146
    assert plan["bytes_archives"] == 127_882_665_618
    assert plan["navtest_yaml_sha256"] == "46a60ff79c4bee40da8a6234c7dde2f4e77fac882cf332445427dc5bbeffa6e2"
    assert [p["n"] for p in plan["pieces"]] == list(range(32))
    assert sum(p["size"] for p in plan["pieces"]) == plan["bytes_archives"]
    assert sum(p["n_navtest_logs"] for p in plan["pieces"]) == 136
    assert all(p["sha256_lfs"] and p["url"].endswith(p["filename"]) and p["kind"] == "test_camera" for p in plan["pieces"])
    b = plan["budget"]
    expect = plan["bytes_archives"] + META_BYTES + CKPT_BYTES + 2 * 300_000_000
    assert b["bytes_expected_stream"] == expect
    assert b["bytes_expected_stream_gb"] == expect / 1e9
    assert b["bytes_expected_stream_gb"] <= JOB2_CAP_GB
    assert JOB1_STREAMED_GB + b["bytes_expected_stream_gb"] <= STUDY_CAP_GB
    assert b["job2_stream_limit_gb"] == JOB2_CAP_GB
    assert abs((STUDY_CAP_GB - JOB1_STREAMED_GB) - b["remaining_gb"]) < 1e-6


def test_make_plan_rejects_a_missing_navtest_log(tmp_path):
    tree = [{"path": "openscene-v1.1/openscene_sensor_test_camera/openscene_sensor_test_camera_0.tgz",
             "size": 100, "lfs": {"oid": "ab" * 32, "size": 100}}]
    # pad 1..31 so numbering is complete, empty logs
    for n in range(1, 32):
        tree.append({"path": f"openscene-v1.1/openscene_sensor_test_camera/openscene_sensor_test_camera_{n}.tgz",
                     "size": 10, "lfs": {"oid": "cd" * 32, "size": 10}})
    index = {f"openscene_sensor_test_{n}": (["log-in-0"] if n == 0 else []) for n in range(32)}
    with pytest.raises(SystemExit, match="not in any shard"):
        make_plan(tree, index, b"unused", ["log-missing"], ["tok"])


def test_make_plan_sums_bytes_and_lists_navtest_logs_on_a_stub():
    tree, index = [], {}
    for n in range(32):
        tree.append({"path": f"d/openscene_sensor_test_camera_{n}.tgz", "size": 1000 + n,
                     "lfs": {"oid": f"{n:064x}", "size": 1000 + n}})
        index[f"openscene_sensor_test_{n}"] = [f"log-{n}", f"other-{n}"]
    logs = [f"log-{n}" for n in range(32)]
    plan = make_plan(tree, index, b"yaml-bytes", logs, [f"t{i}" for i in range(5)])
    assert plan["bytes_archives"] == sum(1000 + n for n in range(32))
    assert plan["navtest_logs"] == 32 and all(p["n_navtest_logs"] == 1 and p["n_logs"] == 2 for p in plan["pieces"])
    assert plan["navtest_yaml_sha256"] == hashlib.sha256(b"yaml-bytes").hexdigest()


def test_navtest_completeness_passes_only_when_every_log_and_scene_is_present():
    logs = [f"L{i}" for i in range(4)]
    per = {l: (2, 2) for l in logs}
    ok = navtest_completeness_report(logs, logs, 8, 8, per)
    assert ok["pass"] and ok["criteria"]["N1_all_navtest_logs_seen"] and ok["criteria"]["N2_all_navtest_scenes_complete"]
    bad_log = navtest_completeness_report(logs, logs[:-1], 8, 8, per)
    assert not bad_log["pass"] and not bad_log["criteria"]["N1_all_navtest_logs_seen"]
    bad_scene = navtest_completeness_report(logs, logs, 7, 8, per)
    assert not bad_scene["pass"] and not bad_scene["criteria"]["N2_all_navtest_scenes_complete"]


def _jpeg(val=80):
    a = np.full((1080, 1920, 3), val, np.uint8)
    b = io.BytesIO(); Image.fromarray(a).save(b, format="JPEG", quality=80); return b.getvalue()


def _tgz(path, members):
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))


def _rec(token, log, i):
    r = {"token": token, "log_name": log, "map_location": "us-ma-boston", "timestamp": 1000 + i,
         "status": np.zeros(8, np.float32), "future": np.zeros((8, 3), np.float32),
         "ego_pose_global": np.array([0.0, 0.0, 0.0])}
    for v in VIEWS:
        r[f"path_{v}"] = f"{log}/CAM_{v}/cur{i}.jpg"
        r[f"path_{v}_prev"] = f"{log}/CAM_{v}/prev{i}.jpg"
    return r


class _Rel:
    """Stand-in encoder / planner used only to exercise the pass."""

    def __init__(self):
        class Core(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.b = torch.nn.Parameter(torch.zeros(1))
            def forward(self, tokens, status):
                return torch.zeros(tokens.shape[0], 8, 3) + 0 * self.b
        self.core = Core()
        self.device = torch.device("cpu")

    def encode(self, clips):
        out = np.zeros((len(clips), 128, 256), np.float32)
        out[:, 0, 0] = clips[:, :, 1].mean((1, 2, 3))  # current-frame level, just to be finite and varying
        out[:, 0, 1] = clips[:, :, 0].mean((1, 2, 3))
        return out



class _MemStream:
    """File-like stand-in for CurlStream used by run_pass tests."""

    def __init__(self, data: bytes):
        self._buf = io.BytesIO(data)
        self.bytes = 0
        self._sha = hashlib.sha256()

    def read(self, n=-1):
        b = self._buf.read(n)
        self.bytes += len(b)
        self._sha.update(b)
        return b

    def finish(self, strict=True):
        while self.read(1 << 20):
            pass
        return {"bytes": self.bytes, "sha256": self._sha.hexdigest(), "returncode": 0, "stderr": ""}

    def snapshot(self):
        return {"bytes": self.bytes, "sha256": self._sha.hexdigest(), "returncode": 0, "stderr": ""}

    def close(self):
        self._buf.close()


def _local_opener(root: Path):
    def opener(url, nbytes=None):
        data = (root / url.rsplit("/", 1)[-1]).read_bytes()
        if nbytes is not None:
            data = data[:nbytes]
        return _MemStream(data)
    def head_fn(url):
        raw = (root / url.rsplit("/", 1)[-1]).read_bytes()
        return {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    return opener, head_fn

def test_run_pass_navtest_completes_scenes_from_one_openscene_prefixed_archive(tmp_path):
    from tools.extract_features import run_pass, piece_name, piece_url
    log = "2021.06.03.13.55.17_veh-35_02419_02561"
    recs = [_rec(f"tok{i}", log, i) for i in range(3)]
    members = {}
    prefix = "openscene-v1.1/sensor_blobs/test"
    for i in range(3):
        for v in VIEWS:
            members[f"{prefix}/{log}/CAM_{v}/cur{i}.jpg"] = _jpeg(40 + i)
            members[f"{prefix}/{log}/CAM_{v}/prev{i}.jpg"] = _jpeg(10 + i)
    fn = "openscene_sensor_test_camera_0.tgz"
    _tgz(tmp_path / fn, members)
    # relpath of a member must match the metadata path
    assert relpath(f"{prefix}/{log}/CAM_F0/cur0.jpg") == f"{log}/CAM_F0/cur0.jpg"
    piece = {"kind": "test_camera", "n": 0, "filename": fn, "url": "http://local/" + fn,
             "size": (tmp_path / fn).stat().st_size, "sha256_lfs": None, "logs": [log]}
    assert piece_name(piece) == fn and piece_url(piece, "http://unused") == "http://local/" + fn

    opener, head_fn = _local_opener(tmp_path)
    meta, c1 = run_pass([piece], recs, _Rel(), tmp_path / "out", tmp_path / "scratch", tmp_path / "small",
                        base_url="http://local", n_c1=3, retry_wait=0, opener=opener, head_fn=head_fn, report="navtest")
    assert meta["stopped"] is None and meta["n_scenes"] == 3 and meta["n_dropped_missing_frames"] == 0
    assert meta["nonfinite_tokens"] == 0 and meta["matching"]["pass"]
    assert meta["matching"]["criteria"]["N1_all_navtest_logs_seen"]
    assert meta["matching"]["criteria"]["N2_all_navtest_scenes_complete"]
    assert (tmp_path / "out" / "pass01_00.npz").exists()
    assert c1 is not None and len(c1["tokens"]) == 3


def test_run_pass_navtest_fails_completeness_if_a_scene_is_missing_a_frame(tmp_path):
    from tools.extract_features import run_pass
    log = "logA"
    recs = [_rec("tok0", log, 0), _rec("tok1", log, 1)]
    members = {}
    prefix = "openscene-v1.1/sensor_blobs/test"
    for i in range(2):
        for v in VIEWS:
            members[f"{prefix}/{log}/CAM_{v}/cur{i}.jpg"] = _jpeg(40)
            if not (i == 1 and v == "R0"):  # drop previous R0 of the second scene
                members[f"{prefix}/{log}/CAM_{v}/prev{i}.jpg"] = _jpeg(10)
    fn = "openscene_sensor_test_camera_1.tgz"
    _tgz(tmp_path / fn, members)
    piece = {"kind": "test_camera", "n": 1, "filename": fn, "url": "http://local/" + fn,
             "size": (tmp_path / fn).stat().st_size, "logs": [log]}

    opener, head_fn = _local_opener(tmp_path)
    meta, _ = run_pass([piece], recs, _Rel(), tmp_path / "out", tmp_path / "scratch", tmp_path / "small",
                       base_url="http://local", n_c1=2, retry_wait=0, opener=opener, head_fn=head_fn, report="navtest")
    assert meta["n_scenes"] == 1 and meta["n_dropped_missing_frames"] == 1
    assert not meta["matching"]["pass"]
    assert meta["matching"]["criteria"]["N1_all_navtest_logs_seen"]
    assert not meta["matching"]["criteria"]["N2_all_navtest_scenes_complete"]
