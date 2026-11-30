"""CPU tests for the navtest plan, completeness report, and job-2 pass over OpenScene-prefixed archives."""
import hashlib, io, json, os, tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from ic041.archive import scan, relpath
from ic041.extract import FrameStore, WindowEngine, VIEWS
from ic041.stepchecks import navtest_completeness_report
from tools.plan_navtest import (
    make_plan, JOB1_STREAMED_GB, JOB2_CAP_GB, JOB2_CAP_BYTES, STUDY_CAP_GB, META_BYTES,
    SCORING_ASSETS_BYTES, CKPT_GB, JOB2_V1_STREAM_GB, JOB2_V1_STREAM_BYTES, JOB2_V2_STREAM_BYTES,
    JOB2_V2_STREAM_GB, HEAD_BYTES_ILLUSTRATIVE, HEAD_BYTES_WORST, HEAD_MAX_BYTES, JOB2_V1_HEAD_BYTES,
    HEAD_BYTES_EXPECTED,
)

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
    illustrative = plan["bytes_archives"] + META_BYTES + HEAD_BYTES_ILLUSTRATIVE  # checkpoint attached, not streamed
    assert illustrative == 129_158_700_427
    assert b["bytes_expected_stream_illustrative"] == illustrative
    assert b["bytes_heads_illustrative"] == 800_000_000
    assert b["bytes_heads_worst"] == 1_000_000_000
    assert b["bytes_heads_v1"] == JOB2_V1_HEAD_BYTES == 600_000_000
    assert b["job2_v1_streamed_bytes"] == JOB2_V1_STREAM_BYTES == 1_076_034_809
    assert b["job2_v2_streamed_bytes"] == JOB2_V2_STREAM_BYTES == 1_053_366_009
    assert b["checkpoint_streamed"] is False
    assert JOB2_CAP_BYTES == 129_197_091_411
    assert b["job2_stream_limit_bytes"] == JOB2_CAP_BYTES == 129_197_091_411
    assert b["job2_stream_limit_gb"] == JOB2_CAP_GB == JOB2_CAP_BYTES / 1e9 == 129.197091411
    this_run = plan["bytes_archives"] + META_BYTES + HEAD_BYTES_EXPECTED
    assert this_run == 128_948_031_627
    assert b["bytes_expected_stream"] == this_run == b["bytes_expected_stream_this_run"]
    assert b["bytes_heads_expected"] == 589_331_200
    assert b["bytes_headroom_this_run"] == JOB2_CAP_BYTES - this_run == 249_059_784
    assert b["bytes_headroom_illustrative"] == JOB2_CAP_BYTES - illustrative == 38_390_984
    worst = plan["bytes_archives"] + META_BYTES + HEAD_BYTES_WORST
    assert worst == 129_358_700_427
    assert b["bytes_expected_stream_worst"] == worst
    assert b["bytes_over_cap_worst"] == worst - JOB2_CAP_BYTES == 161_609_016
    assert this_run <= JOB2_CAP_BYTES < worst
    assert STUDY_CAP_GB == 300.0
    # 160.8 + 3.72 + 1.076034809 + 1.053366009 + 129.197091411 + 4.153507771 = 300.000
    assert 160.8e9 + 3.72e9 + 1_076_034_809 + 1_053_366_009 + 129_197_091_411 + 4_153_507_771 == 300_000_000_000
    assert abs((JOB1_STREAMED_GB + CKPT_GB + JOB2_V1_STREAM_GB + JOB2_V2_STREAM_GB + JOB2_CAP_GB + SCORING_ASSETS_BYTES / 1e9) - 300.0) < 1e-9
    assert b["study_identity_gb"] == 300.0
    assert JOB2_CAP_GB != 129.2 and JOB2_CAP_BYTES != 129_200_000_000


def test_orchestrator_default_stream_limit_is_exact_byte_constant():
    """The enforced default is 129197091411, not a rounded GB value."""
    from tools.run_job2 import STREAM_LIMIT_BYTES, STREAM_LIMIT_GB, resolve_stream_limit_bytes
    from tools.plan_navtest import JOB2_CAP_BYTES, JOB2_CAP_GB
    assert STREAM_LIMIT_BYTES == 129_197_091_411
    assert STREAM_LIMIT_BYTES != 129_197_000_000
    assert STREAM_LIMIT_BYTES != 129_200_000_000
    # int(round(129.197 * 1e9)) is 91,411 B short of the cap; int(round(129.2 * 1e9)) is over it.
    assert int(round(129.197 * 1e9)) == 129_197_000_000
    assert int(round(129.2 * 1e9)) == 129_200_000_000
    assert resolve_stream_limit_bytes() == STREAM_LIMIT_BYTES
    assert resolve_stream_limit_bytes(stream_limit_gb=None, stream_limit_bytes=None) == STREAM_LIMIT_BYTES
    assert resolve_stream_limit_bytes(stream_limit_gb=STREAM_LIMIT_GB) == STREAM_LIMIT_BYTES
    assert resolve_stream_limit_bytes(stream_limit_gb=129.197091411) == STREAM_LIMIT_BYTES
    assert resolve_stream_limit_bytes(stream_limit_gb=float("129.197091411")) == STREAM_LIMIT_BYTES
    assert resolve_stream_limit_bytes(stream_limit_bytes=129_197_091_411) == STREAM_LIMIT_BYTES
    # An explicit --stream-limit-bytes wins.
    assert resolve_stream_limit_bytes(stream_limit_gb=129.2, stream_limit_bytes=129_197_091_411) == STREAM_LIMIT_BYTES
    assert JOB2_CAP_BYTES == STREAM_LIMIT_BYTES
    assert JOB2_CAP_GB == STREAM_LIMIT_GB == STREAM_LIMIT_BYTES / 1e9
    # The default is not obtained by rounding the display GB value, even if that product is close.
    assert resolve_stream_limit_bytes() != int(round(129.197 * 1e9))
    assert resolve_stream_limit_bytes() != int(round(129.2 * 1e9))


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


def test_accept_attached_checkpoint_success_and_mismatch_and_missing(tmp_path):
    from ic041.data import file_sha256
    from tools.run_job2 import accept_attached_checkpoint
    small = tmp_path / "small"; small.mkdir()
    p = tmp_path / "drive_jepa_perception_free_agent_vitl.ckpt"
    p.write_bytes(b"not-the-real-checkpoint")
    want = file_sha256(str(p))
    got, err = accept_attached_checkpoint(p, want, small)
    assert err is None and got == p
    assert want in (small / "ckpt_sha256.txt").read_text()

    small2 = tmp_path / "small2"; small2.mkdir()
    got, err = accept_attached_checkpoint(p, "0" * 64, small2)
    assert got is None and err == "stopped:ckpt_hash"
    recorded = (small2 / "ckpt_sha256.txt").read_text().split()[0]
    assert recorded == want and recorded != "0" * 64

    got, err = accept_attached_checkpoint(None, want, small)
    assert got is None and err == "stopped:ckpt_missing"
    got, err = accept_attached_checkpoint(tmp_path / "no-such-file.ckpt", want, small)
    assert got is None and err == "stopped:ckpt_missing"


def _guard_curl(monkeypatch):
    """Fail the test if curl is invoked (download fallback must not happen)."""
    import subprocess
    calls = []
    real_run = subprocess.run
    real_popen = subprocess.Popen

    def is_curl(cmd):
        if not cmd:
            return False
        if isinstance(cmd, (list, tuple)):
            return len(cmd) > 0 and "curl" in str(cmd[0])
        return "curl" in str(cmd)

    def run(*args, **kwargs):
        cmd = args[0] if args else kwargs.get("args")
        calls.append(("run", cmd))
        if is_curl(cmd):
            raise AssertionError(f"curl must not be invoked: {cmd}")
        return real_run(*args, **kwargs)

    def popen(*args, **kwargs):
        cmd = args[0] if args else kwargs.get("args")
        calls.append(("popen", cmd))
        if is_curl(cmd):
            raise AssertionError(f"curl must not be invoked: {cmd}")
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", popen)
    return calls


def test_mismatch_does_not_download_and_writes_tarball(tmp_path, monkeypatch):
    calls = _guard_curl(monkeypatch)
    yaml_path = tmp_path / "navtest.yaml"
    yaml_path.write_bytes(b"log_names: []\ntokens: []\n")
    sha = hashlib.sha256(yaml_path.read_bytes()).hexdigest()
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"navtest_yaml_sha256": sha, "pieces": [], "n_pieces": 0, "bytes_archives": 0}))
    ckpt = tmp_path / "drive_jepa_perception_free_agent_vitl.ckpt"
    ckpt.write_bytes(b"wrong-weights")
    work = tmp_path / "work"
    from tools.run_job2 import main
    rc = main([
        "--work", str(work), "--drivejepa-dir", str(tmp_path),
        "--allow-cpu", "--no-internet-check", "--min-free-gb", "0", "--min-scratch-gb", "0",
        "--scratch", str(tmp_path / "scratch"),
        "--plan", str(plan_path), "--filter-yaml", str(yaml_path),
        "--checkpoint-path", str(ckpt),
    ])
    assert rc == 2
    status = json.loads((work / "small" / "status.json").read_text())
    assert status["final"] == "stopped:ckpt_hash"
    assert (work / "small" / "small_outputs.tar.gz").is_file()
    assert "wrong" not in (work / "small" / "ckpt_sha256.txt").read_text()  # it's a hash, not the file body
    assert (work / "small" / "ckpt_sha256.txt").read_text().split()[0]
    assert not any("curl" in str(c) for c in calls)


def test_missing_checkpoint_does_not_download(tmp_path, monkeypatch):
    calls = _guard_curl(monkeypatch)
    yaml_path = tmp_path / "navtest.yaml"
    yaml_path.write_bytes(b"log_names: []\ntokens: []\n")
    sha = hashlib.sha256(yaml_path.read_bytes()).hexdigest()
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"navtest_yaml_sha256": sha, "pieces": [], "n_pieces": 0, "bytes_archives": 0}))
    work = tmp_path / "work"
    from tools.run_job2 import main
    rc = main([
        "--work", str(work), "--drivejepa-dir", str(tmp_path),
        "--allow-cpu", "--no-internet-check", "--min-free-gb", "0", "--min-scratch-gb", "0",
        "--scratch", str(tmp_path / "scratch"),
        "--plan", str(plan_path), "--filter-yaml", str(yaml_path),
        # no --checkpoint-path
    ])
    assert rc == 2
    status = json.loads((work / "small" / "status.json").read_text())
    assert status["final"] == "stopped:ckpt_missing"
    assert (work / "small" / "small_outputs.tar.gz").is_file()
    assert not any("curl" in str(c) for c in calls)


class _UrandomReader:
    """File-like source of ``n`` incompressible bytes, generated in chunks so a large member is not held twice."""

    def __init__(self, n):
        self.n = int(n)
        self.pos = 0

    def read(self, k=-1):
        if self.pos >= self.n:
            return b""
        left = self.n - self.pos
        if k is None or k < 0:
            k = left
        k = min(int(k), left)
        self.pos += k
        return os.urandom(k)


def _cam_major_tgz(path, jpeg_fn, *, pad_before_r0=0, include_r0=True, extra_after=0,
                   n_f0=1, n_l0=1, n_r0=None, pad_after_first_r0=0,
                   prefix="openscene-v1.1/sensor_blobs/test", log="logA"):
    """Camera-major test archive: F0, L0, optional padding, optional R0 frames, optional tail.

    If ``pad_after_first_r0`` is set, incompressible bytes are inserted after the first CAM_R0 and
    before any remaining R0 frames, so a scan can be shown to continue past the first R0.
    """
    if include_r0 and n_r0 is None:
        n_r0 = 1
    if not include_r0:
        n_r0 = 0
    # Reuse encoded JPEGs so building many 1080x1920 members stays cheap.
    jpeg = {10: jpeg_fn(10), 40: jpeg_fn(40), 80: jpeg_fn(80)}
    with tarfile.open(path, "w:gz", compresslevel=1) as tf:
        def add(name, data):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

        def add_pad(name, n):
            if n <= 0:
                return
            ti = tarfile.TarInfo(name)
            ti.size = int(n)
            tf.addfile(ti, _UrandomReader(n))

        for i in range(n_f0):
            add(f"{prefix}/{log}/CAM_F0/{i:04d}.jpg", jpeg[10])
        for i in range(n_l0):
            add(f"{prefix}/{log}/CAM_L0/{i:04d}.jpg", jpeg[40])
        add_pad(f"{prefix}/{log}/padding.bin", pad_before_r0)
        if n_r0:
            add(f"{prefix}/{log}/CAM_R0/0000.jpg", jpeg[80])
            add_pad(f"{prefix}/{log}/pad_after_first_r0.bin", pad_after_first_r0)
            for i in range(1, n_r0):
                add(f"{prefix}/{log}/CAM_R0/{i:04d}.jpg", jpeg[80])
        add_pad(f"{prefix}/{log}/tail.bin", extra_after)


def _file_head_opener(root: Path):
    """Open a local archive as a file (not a fully buffered BytesIO) so 500 MB heads stay on disk."""
    from ic041.archive import BoundedStream

    def opener(url, nbytes=None):
        path = root / url.rsplit("/", 1)[-1]
        f = open(path, "rb")
        return BoundedStream(f, nbytes) if nbytes is not None else f

    def head_fn(url):
        path = root / url.rsplit("/", 1)[-1]
        return {"size": path.stat().st_size, "sha256": "ab" * 32}

    return opener, head_fn


def test_item2_continues_past_first_r0_until_32_of_each_are_stored(tmp_path):
    from tools.step0_checks import item2_named_archives, actual_head_bytes, KEEP_HEAD_FRAMES_PER_CAMERA
    path = tmp_path / "openscene_sensor_test_camera_0.tgz"
    pad_after = 3 * 10**6
    tail = 8 * 10**6
    _cam_major_tgz(path, _jpeg, n_f0=32, n_l0=32, n_r0=32, include_r0=True,
                   pad_after_first_r0=pad_after, extra_after=tail)
    file_size = path.stat().st_size
    opener, head_fn = _file_head_opener(tmp_path)
    res, jpgs = item2_named_archives(
        [{"name": path.name, "url": "http://local/" + path.name}],
        500_000_000, opener, head_fn=head_fn,
    )
    rec = res["archives"][path.name]
    assert res["pass"] and rec["has_F0_L0_R0"]
    assert rec["stopped_reason"] == "needed_frames_stored"
    assert rec["stopped_reason"] != "all_cameras_seen"
    r0 = rec["first_offset"]["CAM_R0"]
    assert r0 <= rec["bytes_read"]
    # Must have kept reading after the first R0 (the gap sits between R0 #1 and R0 #2).
    assert rec["bytes_read"] > r0 + pad_after
    assert rec["bytes_read"] < file_size
    assert rec["bytes_read"] < file_size - tail // 2  # did not drain the tail
    assert rec["frames_stored"] == {"CAM_F0": 32, "CAM_L0": 32, "CAM_R0": 32}
    assert rec["camera_counts"]["CAM_R0"] >= KEEP_HEAD_FRAMES_PER_CAMERA
    assert rec["image_hw_examples"]["CAM_F0"] == [1080, 1920]
    assert rec["image_hw_examples"]["CAM_L0"] == [1080, 1920]
    assert rec["image_hw_examples"]["CAM_R0"] == [1080, 1920]
    r0_stored = sum(1 for rp in jpgs[path.name] if "/CAM_R0/" in rp)
    assert r0_stored == 32
    assert actual_head_bytes({"item2_archives": res}) == rec["bytes_read"] == res["bytes_read"]


def test_item2_does_not_stop_at_the_first_r0(tmp_path):
    """A single R0 plus a tail must not end the named-shard head at the first R0."""
    from tools.step0_checks import item2_named_archives, actual_head_bytes
    path = tmp_path / "openscene_sensor_test_camera_0.tgz"
    extra = 20 * 10**6
    _cam_major_tgz(path, _jpeg, include_r0=True, n_r0=1, extra_after=extra)
    file_size = path.stat().st_size
    opener, head_fn = _file_head_opener(tmp_path)
    res, _ = item2_named_archives(
        [{"name": path.name, "url": "http://local/" + path.name}],
        500_000_000, opener, head_fn=head_fn,
    )
    rec = res["archives"][path.name]
    assert res["pass"] and rec["has_F0_L0_R0"]
    assert rec["stopped_reason"] != "all_cameras_seen"
    assert rec["stopped_reason"] == "eof"
    assert rec["frames_stored"]["CAM_R0"] == 1
    assert rec["camera_counts"].get("CAM_R0") == 1
    # The previous first-R0 stop left the 20 MB tail unread; that behaviour is gone.
    assert rec["bytes_read"] > extra
    assert rec["bytes_read"] >= file_size - 1024
    assert rec["first_offset"]["CAM_R0"] <= rec["bytes_read"]
    assert rec["first_offset"]["CAM_F0"] <= rec["first_offset"]["CAM_L0"]
    assert actual_head_bytes({"item2_archives": res}) == rec["bytes_read"]


def test_item2_r0_after_300mb_before_500mb_passes_and_records_offset(tmp_path):
    from tools.step0_checks import item2_named_archives, actual_head_bytes
    path = tmp_path / "openscene_sensor_test_camera_1.tgz"
    pad = 350_000_000
    _cam_major_tgz(path, _jpeg, n_f0=32, n_l0=32, n_r0=32, pad_before_r0=pad,
                   include_r0=True, extra_after=8_000_000)
    opener, head_fn = _file_head_opener(tmp_path)
    res, _ = item2_named_archives(
        [{"name": path.name, "url": "http://local/" + path.name}],
        500_000_000, opener, head_fn=head_fn,
    )
    rec = res["archives"][path.name]
    assert res["pass"] and rec["has_F0_L0_R0"]
    assert rec["stopped_reason"] == "needed_frames_stored"
    r0 = rec["first_offset"]["CAM_R0"]
    assert r0 > 300_000_000
    assert r0 < 500_000_000
    assert 300_000_000 < rec["bytes_read"] < 500_000_000
    assert rec["bytes_read"] >= r0
    assert rec["frames_stored"]["CAM_R0"] == 32
    assert rec["image_hw_examples"]["CAM_R0"] == [1080, 1920]
    assert actual_head_bytes({"item2_archives": res}) == rec["bytes_read"]


def test_item2_r0_seen_but_fewer_than_32_by_500mb_still_passes(tmp_path):
    from tools.step0_checks import item2_named_archives, actual_head_bytes
    path = tmp_path / "openscene_sensor_test_camera_1.tgz"
    # First R0 after ~490 MB, only a few R0 frames, then more incompressible bytes: the 500 MB cap is hit first.
    _cam_major_tgz(path, _jpeg, n_f0=32, n_l0=32, n_r0=3, include_r0=True,
                   pad_before_r0=490_000_000, extra_after=20_000_000)
    opener, head_fn = _file_head_opener(tmp_path)
    res, _ = item2_named_archives(
        [{"name": path.name, "url": "http://local/" + path.name}],
        500_000_000, opener, head_fn=head_fn,
    )
    rec = res["archives"][path.name]
    assert rec["has_F0_L0_R0"]
    assert res["pass"]
    assert rec["stopped_reason"] == "max_bytes"
    assert rec["camera_counts"].get("CAM_R0", 0) >= 1
    assert rec["camera_counts"].get("CAM_R0", 0) < 32
    assert rec["frames_stored"]["CAM_R0"] < 32
    assert rec["frames_stored"]["CAM_R0"] == rec["camera_counts"]["CAM_R0"]
    assert rec["first_offset"]["CAM_R0"] < 500_000_000
    assert rec["bytes_read"] == 500_000_000 or rec["bytes_read"] >= 500_000_000 - 1024
    assert rec["bytes_read"] <= 500_000_000
    assert rec["image_hw_examples"]["CAM_R0"] == [1080, 1920]
    assert actual_head_bytes({"item2_archives": res}) == rec["bytes_read"]


def test_item2_r0_absent_at_500mb_fails(tmp_path):
    from tools.step0_checks import item2_named_archives, actual_head_bytes
    path = tmp_path / "openscene_sensor_test_camera_1.tgz"
    _cam_major_tgz(path, _jpeg, pad_before_r0=520_000_000, include_r0=False)
    opener, head_fn = _file_head_opener(tmp_path)
    res, _ = item2_named_archives(
        [{"name": path.name, "url": "http://local/" + path.name}],
        500_000_000, opener, head_fn=head_fn,
    )
    rec = res["archives"][path.name]
    assert not res["pass"]
    assert not rec["has_F0_L0_R0"]
    assert rec["camera_counts"].get("CAM_R0", 0) == 0
    assert "CAM_R0" not in rec["first_offset"]
    assert rec["stopped_reason"] == "max_bytes"
    assert rec["bytes_read"] == 500_000_000 or rec["bytes_read"] >= 500_000_000 - 1024
    assert rec["bytes_read"] <= 500_000_000
    assert rec["camera_counts"].get("CAM_F0", 0) >= 1
    assert rec["camera_counts"].get("CAM_L0", 0) >= 1
    assert actual_head_bytes({"item2_archives": res}) == rec["bytes_read"]


def test_item2_fail_does_not_start_the_pass_and_bills_actual_bytes(tmp_path, monkeypatch):
    """A failing item 2 stops the orchestrator before run_pass; actual head bytes are billed."""
    calls = _guard_curl(monkeypatch)
    yaml_path = tmp_path / "navtest.yaml"
    yaml_path.write_bytes(b"log_names: []\ntokens: []\n")
    sha = hashlib.sha256(yaml_path.read_bytes()).hexdigest()
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({
        "navtest_yaml_sha256": sha,
        "pieces": [
            {"filename": "openscene_sensor_test_camera_0.tgz", "url": "http://local/a", "n": 0, "size": 10, "logs": []},
            {"filename": "openscene_sensor_test_camera_1.tgz", "url": "http://local/b", "n": 1, "size": 10, "logs": []},
        ],
        "n_pieces": 2,
        "bytes_archives": 20,
    }))
    ckpt = tmp_path / "drive_jepa_perception_free_agent_vitl.ckpt"
    ckpt.write_bytes(b"dummy-weights")
    want = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    work = tmp_path / "work"
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    (meta_dir / "logA.pkl").write_bytes(b"placeholder")

    fail_stats = {
        "pass": False,
        "item2_archives": {
            "pass": False,
            "bytes_read": 800_000_123,
            "archives": {
                "openscene_sensor_test_camera_0.tgz": {
                    "bytes_read": 300_000_000,
                    "has_F0_L0_R0": True,
                    "camera_counts": {"CAM_F0": 1, "CAM_L0": 1, "CAM_R0": 1},
                    "first_offset": {"CAM_F0": 10, "CAM_L0": 20, "CAM_R0": 30},
                },
                "openscene_sensor_test_camera_1.tgz": {
                    "bytes_read": 500_000_123,
                    "has_F0_L0_R0": False,
                    "camera_counts": {"CAM_F0": 1, "CAM_L0": 1},
                    "first_offset": {"CAM_F0": 10, "CAM_L0": 20},
                    "stopped_reason": "max_bytes",
                },
            },
        },
    }

    import tools.run_job2 as run_job2
    import tools.step0_checks as step0_checks
    import ic041.released as released

    monkeypatch.setattr(released, "load_released", lambda *a, **k: object())

    def fake_step0(*a, **k):
        out = Path(a[5]) if len(a) > 5 else k.get("out")
        if out is not None:
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out) / "step0_stats.json").write_text(json.dumps(fail_stats))
        return fail_stats

    monkeypatch.setattr(step0_checks, "run_step0", fake_step0)

    pass_called = []

    def fake_pass(*a, **k):
        pass_called.append(True)
        raise AssertionError("the 32-archive pass must not start after item 2 fails")

    monkeypatch.setattr(run_job2, "run_pass", fake_pass)

    from tools.run_job2 import main
    rc = main([
        "--work", str(work), "--drivejepa-dir", str(tmp_path),
        "--allow-cpu", "--no-internet-check", "--min-free-gb", "0", "--min-scratch-gb", "0",
        "--scratch", str(tmp_path / "scratch"),
        "--plan", str(plan_path), "--filter-yaml", str(yaml_path),
        "--checkpoint-path", str(ckpt), "--ckpt-sha256", want,
        "--meta-dir", str(meta_dir),
        "--expected-scenes", "0",
    ])
    assert rc == 1
    assert pass_called == []
    status = json.loads((work / "small" / "status.json").read_text())
    assert status["final"] == "stopped:step0_failed"
    log = (work / "small" / "log.txt").read_text()
    assert "head_bytes_read=800000123" in log
    assert "the 32-archive pass does not start" in log
    assert (work / "small" / "small_outputs.tar.gz").is_file()
    assert not any("curl" in str(c) for c in calls)


def test_job2_retry_guard_stops_before_a_retry_that_would_exceed_plan_size_budget(tmp_path):
    """Hole in the Job 1 retry estimate: a short failed attempt plus a full-size retry can exceed the remaining budget.

    With the Job 2 guard on, that retry must not start. With the guard off (Job 1 default), the same case still starts the retry.
    """
    from ic041.extract import FrameStore
    from tools.extract_features import stream_piece, TruncatedStream

    log = "logA"
    prefix = "openscene-v1.1/sensor_blobs/test"
    members = {}
    for v in VIEWS:
        members[f"{prefix}/{log}/CAM_{v}/a.jpg"] = _jpeg(40)
    # Incompressible padding so the archive is larger than twice the partial-read size.
    members[f"{prefix}/{log}/pad.bin"] = os.urandom(8_000)
    fn = "openscene_sensor_test_camera_0.tgz"
    _tgz(tmp_path / fn, members)
    size = (tmp_path / fn).stat().st_size
    x = 300
    assert 0 < 2 * x <= size
    budget_left = size  # first attempt may start; X + size exceeds; X + X does not
    assert x + x <= budget_left < x + size

    piece = {"kind": "test_camera", "n": 0, "filename": fn, "url": "http://local/" + fn,
             "size": size, "sha256_lfs": None, "logs": [log]}
    raw = (tmp_path / fn).read_bytes()

    class _Engine:
        needed = None
        handler = staticmethod(lambda rp, data: None)

    def _open_count(fail_first=True):
        calls = []

        def opener(url, nbytes=None):
            calls.append(url)
            data = raw
            if nbytes is not None:
                data = data[:nbytes]
            if fail_first and len(calls) == 1:
                return _MemStream(data[:x])
            return _MemStream(data)

        def head_fn(url):
            return {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}

        return opener, head_fn, calls

    def _store():
        d = tmp_path / f"store_{len(list(tmp_path.glob('store_*')))}"
        d.mkdir()
        return FrameStore(str(d / "frames.u8"))

    # Guard on: do not start the retry.
    opener, head_fn, calls = _open_count()
    store = _store()
    try:
        with pytest.raises(TruncatedStream) as err:
            stream_piece(piece, "http://local", _Engine(), store, opener, head_fn,
                         max_attempts=3, retry_wait=0, budget_left=budget_left,
                         retry_budget_uses_plan_size=True)
    finally:
        store.close()
    e = err.value
    assert e.reason == "stream_limit"
    assert len(e.attempts) == 1
    assert len(calls) == 1
    assert e.bytes_streamed == e.attempts[0]["bytes"] == x
    assert e.attempts[0]["bytes"] + size > budget_left
    assert e.attempts[0]["bytes"] + e.attempts[0]["bytes"] <= budget_left

    # Guard off (Job 1 default): the same case still starts the retry (old check uses the failed attempt's bytes).
    opener, head_fn, calls = _open_count()
    store = _store()
    try:
        rec, _ = stream_piece(piece, "http://local", _Engine(), store, opener, head_fn,
                              max_attempts=3, retry_wait=0, budget_left=budget_left)
    finally:
        store.close()
    assert len(calls) >= 2
    assert rec["verified"] and len(rec["attempts"]) == 2
    assert rec["attempts"][0]["bytes"] == x
    assert rec["bytes"] == x + size

    # Guard on, but remaining room for a full-size retry: the retry is allowed to start.
    opener, head_fn, calls = _open_count()
    store = _store()
    try:
        rec, _ = stream_piece(piece, "http://local", _Engine(), store, opener, head_fn,
                              max_attempts=3, retry_wait=0, budget_left=size + x,
                              retry_budget_uses_plan_size=True)
    finally:
        store.close()
    assert len(calls) == 2
    assert rec["verified"] and rec["bytes"] == x + size
