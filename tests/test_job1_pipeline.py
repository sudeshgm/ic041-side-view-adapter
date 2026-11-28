import json, sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from synth_job1 import make_ckpt, make_world, have_drivejepa, DJ

pytestmark = pytest.mark.skipif(not have_drivejepa(), reason="Drive-JEPA checkout / einops not available")
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("w")
    w = make_world(root)
    make_ckpt(root / "tiny.ckpt")
    w["ckpt"] = root / "tiny.ckpt"
    return w


def test_released_tiny_encode_shapes(world):
    from ic041.released import load_released
    rel = load_released(str(world["ckpt"]), DJ, "cpu", "tiny", None)
    tok = rel.encode(np.random.default_rng(0).random((2, 3, 2, 256, 512)).astype(np.float32))
    assert tok.shape == (2, 128, 256) and tok.dtype == np.float16 and np.isfinite(tok.astype(np.float32)).all()


def test_c1_end_to_end_matches_cached_planner(world):
    from ic041.released import load_released
    from ic041.upstream import build_upstream_model
    from ic041.checks import c1_end_to_end
    import torch
    rel = load_released(str(world["ckpt"]), DJ, "cpu", "tiny", None)
    rng = np.random.default_rng(1)
    clips = rng.random((3, 3, 2, 256, 512)).astype(np.float32)
    status = rng.standard_normal((3, 8)).astype(np.float32)
    toks = rel.encode(clips)
    model = build_upstream_model(DJ, rel.encoder32, rel.state_dict, rel.dim)
    res = c1_end_to_end(model, rel.core, clips, toks, status, "cpu")
    # fp16 token cache vs fp32 end to end: tolerance 1e-2 m. The tiny random planner has large outputs, so also check the pass logic.
    assert res["finite"] and res["max_abs_diff_xy_m"] < 5e-2
    bad = c1_end_to_end(model, rel.core, clips, toks * 1.5, status, "cpu")
    assert not bad["pass"] and bad["max_abs_diff_xy_m"] > res["max_abs_diff_xy_m"]


def test_step0_runs_and_reports(world, tmp_path):
    from ic041.released import load_released
    import step0_checks as S  # tools/ on path
    rel = load_released(str(world["ckpt"]), DJ, "cpu", "tiny", None)
    S.item5_preprocessing_tests = lambda *a, **k: {"pass": True, "summary": "stubbed in this test", "criteria": ""}
    st = S.run_step0(rel, "tiny", str(world["meta_src"]), str(world["filter"]), DJ, tmp_path / "s0", world["base_url"], 1, 50_000_000, world["n_scenes"],
                     repo_root=str(REPO))
    assert st["item1_encoder"]["pass"] and st["item2_archives"]["pass"] and st["item3_metadata"]["pass"]
    i4 = st["item4_side_crops"]
    assert i4["n_scenes_found"] >= 6 and set(i4["criteria"]) >= {"S1_all_finite", "S4_cos_L0_R0_below_0.99"}
    assert (tmp_path / "s0/step0_report.md").exists() and json.load(open(tmp_path / "s0/step0_stats.json"))["pass"] == st["pass"]
    assert "Side-crop criteria" in (tmp_path / "s0/step0_report.md").read_text()


def test_step0_item3_fails_on_wrong_count(world):
    import step0_checks as S
    r = S.item3_metadata(str(world["meta_src"]), str(world["filter"]), world["n_scenes"] + 1)
    assert not r["pass"]


def test_item5_runs_real_pytest(world):
    import step0_checks as S
    r = S.item5_preprocessing_tests(str(REPO), DJ)
    assert r["pass"], r


def test_run_pair_records_pairing_and_shards(world, tmp_path):
    from ic041.released import load_released
    from ic041.scene_meta import iter_scenes
    import yaml
    from extract_features import run_pair
    rel = load_released(str(world["ckpt"]), DJ, "cpu", "tiny", None)
    flt = yaml.safe_load(open(world["filter"]))
    recs = list(iter_scenes(world["meta_src"], flt["log_names"], flt["tokens"]))
    meta, c1 = run_pair(1, recs, rel, tmp_path / "out", tmp_path / "scr", world["base_url"], n_c1=4)
    assert meta["n_scenes"] == world["n_scenes"] and meta["pairing"]["pass"] and meta["pairing"]["log_overlap_fraction"] == 1.0
    assert c1["clips"].shape[0] == 4 and c1["tokens_f0"].shape == (4, 128, 256)
    z = np.load(tmp_path / "out/pair01_00.npz")
    assert z["tokens"].shape[1:] == (3, 128, 256) and z["front_traj"].shape[1:] == (8, 3)
    assert not (tmp_path / "scr/prev_1.u8").exists()  # temporary store removed


def test_orchestrator_end_to_end_and_resume(world, tmp_path, monkeypatch):
    import step0_checks as S, run_job1 as R
    monkeypatch.setattr(S, "item5_preprocessing_tests", lambda *a, **k: {"pass": True, "summary": "stubbed", "criteria": ""})
    work = tmp_path / "work"
    argv = ["--work", str(work), "--drivejepa-dir", DJ, "--filter-yaml", str(world["filter"]), "--ckpt", str(world["ckpt"]), "--ckpt-sha256", "",
            "--meta-src", str(world["meta_tgz"]), "--base-url", world["base_url"], "--arch", "tiny", "--allow-cpu", "--no-internet-check", "--min-free-gb", "0", "--min-scratch-gb", "0",
            "--expected-scenes", str(world["n_scenes"]), "--head-mb", "50", "--train-n", "300", "--val-n", "30", "--max-pairs", "1",
            "--target-scenes", "50", "--session-seconds", "3600", "--first-pair-estimate", "10", "--reserve-seconds", "60"]
    assert R.main(argv) == 0
    small, private = work / "small", work / "private"
    for f in ("env_report.json", "step0_report.md", "step0_stats.json", "c1.json", "c2.json", "c3.json", "checks.md", "manifest_counts.json",
              "manifest_train_tokens.csv", "manifest_val_tokens.csv", "SHA256SUMS.txt", "run_meta.json", "status.json", "status.txt", "small_outputs.tar.gz"):
        assert (small / f).exists(), f
    st = json.load(open(small / "status.json"))
    assert st["final"] == "complete" and st["scenes_total"] == world["n_scenes"] and "step0" in st["phases_done"]
    assert json.load(open(small / "c3.json"))["train_val_log_overlap"] == 0
    assert (small / "small_outputs.tar.gz").stat().st_size < 20 * 2**20
    assert not list(small.glob("*.npz")) and (private / "train_00.npz").exists()  # features stay in the private directory
    # resume: second run does not redo the pair (meta file untouched) and still completes
    m = (private / "pair01_meta.json").stat().st_mtime_ns
    assert R.main(argv) == 0 and (private / "pair01_meta.json").stat().st_mtime_ns == m


def test_orchestrator_stops_when_no_time(world, tmp_path, monkeypatch):
    import step0_checks as S, run_job1 as R
    monkeypatch.setattr(S, "item5_preprocessing_tests", lambda *a, **k: {"pass": True, "summary": "stubbed", "criteria": ""})
    work = tmp_path / "w2"
    argv = ["--work", str(work), "--drivejepa-dir", DJ, "--filter-yaml", str(world["filter"]), "--ckpt", str(world["ckpt"]), "--ckpt-sha256", "",
            "--meta-dir", str(world["meta_src"]), "--base-url", world["base_url"], "--arch", "tiny", "--allow-cpu", "--no-internet-check", "--min-free-gb", "0", "--min-scratch-gb", "0",
            "--expected-scenes", str(world["n_scenes"]), "--head-mb", "50", "--session-seconds", "100", "--reserve-seconds", "50"]
    assert R.main(argv) == 1  # no scenes extracted: stops with a status and a small bundle, no crash
    st = json.load(open(work / "small/status.json"))
    assert st["final"] == "stopped:no_scenes" and st["extraction_stop"].startswith("time")


def test_orchestrator_refuses_without_gpu(world, tmp_path):
    import run_job1 as R
    argv = ["--work", str(tmp_path / "w3"), "--drivejepa-dir", DJ, "--filter-yaml", str(world["filter"]), "--ckpt", str(world["ckpt"]),
            "--no-internet-check"]
    assert R.main(argv) == 2
    assert json.load(open(tmp_path / "w3/small/status.json"))["final"] == "stopped:no_gpu"


def test_orchestrator_stops_on_pairing_failure(world, tmp_path, monkeypatch):
    import step0_checks as S, run_job1 as R
    monkeypatch.setattr(S, "item5_preprocessing_tests", lambda *a, **k: {"pass": True, "summary": "stubbed", "criteria": ""})
    real = R.run_pair
    def failing(pair, recs, rel, out, scratch, base_url, **k):
        meta, c1 = real(pair, recs, rel, out, scratch, base_url, **k)
        meta["pairing"]["pass"] = False
        return meta, c1
    monkeypatch.setattr(R, "run_pair", failing)
    work = tmp_path / "w4"
    argv = ["--work", str(work), "--drivejepa-dir", DJ, "--filter-yaml", str(world["filter"]), "--ckpt", str(world["ckpt"]), "--ckpt-sha256", "",
            "--meta-dir", str(world["meta_src"]), "--base-url", world["base_url"], "--arch", "tiny", "--allow-cpu", "--no-internet-check", "--min-free-gb", "0", "--min-scratch-gb", "0",
            "--expected-scenes", str(world["n_scenes"]), "--head-mb", "50", "--first-pair-estimate", "10", "--reserve-seconds", "60", "--session-seconds", "3600"]
    assert R.main(argv) == 1
    st = json.load(open(work / "small/status.json"))
    assert st["final"] == "stopped:pairing_failed_at_pair_1" and (work / "small/small_outputs.tar.gz").exists()


def test_resume_from_previous_output_does_not_redo_pairs(world, tmp_path, monkeypatch):
    import hashlib, step0_checks as S, run_job1 as R
    monkeypatch.setattr(S, "item5_preprocessing_tests", lambda *a, **k: {"pass": True, "summary": "stubbed", "criteria": ""})
    def argv(work, extra=()):
        return ["--work", str(work), "--drivejepa-dir", DJ, "--filter-yaml", str(world["filter"]), "--ckpt", str(world["ckpt"]), "--ckpt-sha256", "",
                "--meta-dir", str(world["meta_src"]), "--base-url", world["base_url"], "--arch", "tiny", "--allow-cpu", "--no-internet-check", "--min-free-gb", "0", "--min-scratch-gb", "0",
                "--expected-scenes", str(world["n_scenes"]), "--head-mb", "50", "--train-n", "300", "--val-n", "30", "--max-pairs", "1",
                "--target-scenes", "50", "--first-pair-estimate", "10", "--reserve-seconds", "60", "--session-seconds", "3600", *extra]
    assert R.main(argv(tmp_path / "A")) == 0
    # a new session starts with an empty working folder; the earlier output is mounted read-only elsewhere
    assert R.main(argv(tmp_path / "B", ["--resume-from", str(tmp_path / "A")])) == 0
    h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert h(tmp_path / "A/private/pair01_meta.json") == h(tmp_path / "B/private/pair01_meta.json")  # copied, not recomputed
    assert "resume: copied" in (tmp_path / "B/small/log.txt").read_text()
    assert json.load(open(tmp_path / "B/small/status.json"))["final"] == "complete"


# ---- verified streaming, retries, stop paths --------------------------------------------------------------------
import hashlib
from synth_job1 import serve
from ic041 import netstream as N


@pytest.fixture
def fast_net(monkeypatch):
    monkeypatch.setattr(N, "DEFAULT_RETRY", 0)
    monkeypatch.setattr(N, "DEFAULT_RETRY_DELAY", 1)


def _pair_setup(world):
    import yaml
    from ic041.released import load_released
    from ic041.scene_meta import iter_scenes
    rel = load_released(str(world["ckpt"]), DJ, "cpu", "tiny", None)
    flt = yaml.safe_load(open(world["filter"]))
    return rel, list(iter_scenes(world["meta_src"], flt["log_names"], flt["tokens"]))


def _sizes(world):
    return {n: (world["root"] / n).stat().st_size for n in ("navtrain_history_1.tgz", "navtrain_current_1.tgz")}


def test_verified_archives_are_scored(world, tmp_path, fast_net):
    from extract_features import run_pair
    rel, recs = _pair_setup(world)
    with serve(world["root"]) as S:
        meta, _ = run_pair(1, recs, rel, tmp_path / "o", tmp_path / "s", S.url, n_c1=2, retry_wait=0)
    assert meta["archives_verified"] and meta["n_attempts"] == 1 and meta["pairing"]["pass"] and meta["n_scenes"] == world["n_scenes"]
    a = meta["attempts"][0]
    for k, name in (("history", "navtrain_history_1.tgz"), ("current", "navtrain_current_1.tgz")):
        assert a[k]["verified"] and a[k]["size_ok"] and a[k]["sha256_ok"] is True and a[k]["bytes"] == _sizes(world)[name]
        assert a[k]["expected_sha256"] == hashlib.sha256((world["root"] / name).read_bytes()).hexdigest()
    assert meta["bytes_streamed"] == sum(_sizes(world).values())


def test_truncated_first_attempt_is_retried_and_bytes_counted(world, tmp_path, fast_net):
    from extract_features import run_pair
    rel, recs = _pair_setup(world)
    with serve(world["root"], cut=1) as S:   # the first full GET of each archive ends early; later ones are complete
        meta, _ = run_pair(1, recs, rel, tmp_path / "o", tmp_path / "s", S.url, n_c1=2, retry_wait=0)
    A = meta["attempts"]
    # attempt 1: history cut; attempt 2: history complete, current cut; attempt 3: both complete
    assert meta["n_attempts"] == 3 and [a["verified"] for a in A] == [False, False, True]
    h0 = A[0]["history"]
    assert not h0["verified"] and not h0["size_ok"] and (h0["tar_truncated"] or h0["curl_error"]) and "current" not in A[0]
    assert A[1]["history"]["verified"] and not A[1]["current"]["verified"]
    streamed = sum(a[k]["bytes"] for a in A for k in ("history", "current") if k in a)
    assert meta["bytes_streamed"] == streamed > sum(_sizes(world).values())   # retried bytes are counted
    assert meta["n_scenes"] == world["n_scenes"] and meta["pairing"]["pass"]


def test_curl_retry_duplicate_prefix_is_a_size_mismatch_then_retry(world, tmp_path, monkeypatch):
    from extract_features import run_pair
    monkeypatch.setattr(N, "DEFAULT_RETRY", 2); monkeypatch.setattr(N, "DEFAULT_RETRY_DELAY", 1)
    rel, recs = _pair_setup(world)
    with serve(world["root"], cut=1) as S:
        meta, _ = run_pair(1, recs, rel, tmp_path / "o", tmp_path / "s", S.url, n_c1=2, retry_wait=0)
    h0 = meta["attempts"][0]["history"]
    # curl restarted the transfer into the pipe: the stream is corrupt (tar unreadable and/or more bytes than the server's size)
    assert not h0["verified"] and (h0["tar_truncated"] or h0["bytes"] > _sizes(world)["navtrain_history_1.tgz"])
    assert meta["attempts"][-1]["verified"] and meta["archives_verified"]


def test_nonzero_curl_exit_after_complete_read_is_not_scored(world, tmp_path, fast_net):
    """The tar stream reads fine and the byte count matches, but curl reports a non-zero exit code: unverified."""
    from extract_features import run_pair, TruncatedStream
    rel, recs = _pair_setup(world)
    class BadExit(N.CurlStream):
        def finish(self, strict=True):
            info = super().finish(strict=False); info["returncode"] = 92
            raise N.CurlError("curl exit 92: simulated", info)
    with serve(world["root"]) as S:
        with pytest.raises(TruncatedStream) as e:
            run_pair(1, recs, rel, tmp_path / "o", tmp_path / "s", S.url, retry_wait=0, opener=lambda url: BadExit(url))
    h = e.value.attempts[0]["history"]
    assert len(e.value.attempts) == 3 and h["size_ok"] and h["sha256_ok"] is True and h["returncode"] == 92 and not h["verified"] and "92" in h["curl_error"]
    assert not list((tmp_path / "o").glob("pair01_*"))


def test_three_failed_attempts_stop_without_scoring(world, tmp_path, fast_net):
    from extract_features import run_pair, TruncatedStream
    rel, recs = _pair_setup(world)
    with serve(world["root"], cut=-1) as S:
        with pytest.raises(TruncatedStream) as e:
            run_pair(1, recs, rel, tmp_path / "o", tmp_path / "s", S.url, n_c1=2, retry_wait=0)
        assert S.gets["navtrain_history_1.tgz"] == 3
    assert e.value.reason == "truncated_stream" and len(e.value.attempts) == 3 and e.value.bytes_streamed > 0
    assert not list((tmp_path / "o").glob("pair01_*"))             # no shards, no pair meta: nothing was scored
    assert all("pairing" not in a for a in e.value.attempts)
    assert not (tmp_path / "s/prev_1.u8").exists()


def test_stream_budget_stops_retries(world, tmp_path, fast_net):
    from extract_features import run_pair, TruncatedStream
    rel, recs = _pair_setup(world)
    with serve(world["root"], cut=-1) as S:
        with pytest.raises(TruncatedStream) as e:
            run_pair(1, recs, rel, tmp_path / "o", tmp_path / "s", S.url, retry_wait=0, budget_bytes=1000)
    assert e.value.reason == "stream_limit" and len(e.value.attempts) == 1


def test_missing_server_size_means_unverified(world, tmp_path, fast_net):
    from extract_features import run_pair, TruncatedStream
    rel, recs = _pair_setup(world)
    def no_head(url):
        raise N.CurlError("HEAD failed")
    with serve(world["root"]) as S:
        with pytest.raises(TruncatedStream) as e:
            run_pair(1, recs, rel, tmp_path / "o", tmp_path / "s", S.url, retry_wait=0, head_fn=no_head, max_attempts=2)
    assert len(e.value.attempts) == 2 and "head" in e.value.attempts[0]["history"]["curl_error"] and e.value.bytes_streamed == 0


def _argv(work, world, base_url, extra=()):
    return ["--work", str(work), "--drivejepa-dir", DJ, "--filter-yaml", str(world["filter"]), "--ckpt", str(world["ckpt"]), "--ckpt-sha256", "",
            "--meta-dir", str(world["meta_src"]), "--base-url", base_url, "--arch", "tiny", "--allow-cpu", "--no-internet-check", "--min-free-gb", "0", "--min-scratch-gb", "0",
            "--expected-scenes", str(world["n_scenes"]), "--head-mb", "50", "--train-n", "300", "--val-n", "30", "--max-pairs", "1",
            "--target-scenes", "50", "--first-pair-estimate", "10", "--reserve-seconds", "60", "--session-seconds", "3600", "--retry-wait", "0", *extra]


def test_orchestrator_truncated_stream_writes_reports_and_tarball(world, tmp_path, monkeypatch, fast_net):
    import step0_checks as S0, run_job1 as R
    import tarfile
    monkeypatch.setattr(S0, "item5_preprocessing_tests", lambda *a, **k: {"pass": True, "summary": "stubbed", "criteria": ""})
    work = tmp_path / "w5"
    with serve(world["root"], cut=-1) as S:
        assert R.main(_argv(work, world, S.url)) == 1
    st = json.load(open(work / "small/status.json"))
    assert st["final"] == "stopped:truncated_stream" and st["extraction_stop"] == "truncated_stream"
    f = json.load(open(work / "small/pair01_stream_failure.json"))
    assert f["reason"] == "truncated_stream" and len(f["attempts"]) == 3 and "not scored" in f["note"]
    assert st["streamed_gb"] >= 0
    checks = (work / "small/checks.md").read_text()
    assert "truncated_stream" in checks and "P1/P2 not scored" in checks
    assert not (work / "private/pair01_meta.json").exists()
    with tarfile.open(work / "small/small_outputs.tar.gz") as tf:
        names = tf.getnames()
    assert {"checks.md", "status.json", "pair01_stream_failure.json", "run_meta.json", "env_report.json", "step0_report.md"} <= set(names)


def test_orchestrator_verified_run_counts_bytes(world, tmp_path, monkeypatch, fast_net):
    import step0_checks as S0, run_job1 as R
    monkeypatch.setattr(S0, "item5_preprocessing_tests", lambda *a, **k: {"pass": True, "summary": "stubbed", "criteria": ""})
    work = tmp_path / "w6"
    with serve(world["root"], cut=1) as S:
        assert R.main(_argv(work, world, S.url)) == 0
    m = json.load(open(work / "private/pair01_meta.json"))
    assert m["n_attempts"] == 3 and m["archives_verified"]
    checks = (work / "small/checks.md").read_text()
    assert "archives verified True (attempts 3" in checks and "C2 token health" in checks and "C3 counts" in checks


def test_stop_paths_always_write_checks_and_tarball(world, tmp_path):
    import run_job1 as R
    work = tmp_path / "w7"
    assert R.main(["--work", str(work), "--drivejepa-dir", DJ, "--filter-yaml", str(world["filter"]), "--no-internet-check"]) == 2   # no GPU
    for f in ("checks.md", "status.json", "run_meta.json", "env_report.json", "small_outputs.tar.gz"):
        assert (work / "small" / f).exists(), f
    assert "stopped:no_gpu" in (work / "small/checks.md").read_text()


def test_low_scratch_stops_with_tarball(world, tmp_path):
    import run_job1 as R
    work = tmp_path / "w8"
    assert R.main(["--work", str(work), "--drivejepa-dir", DJ, "--filter-yaml", str(world["filter"]), "--no-internet-check", "--allow-cpu",
                   "--min-free-gb", "0", "--min-scratch-gb", "1e9"]) == 2
    assert json.load(open(work / "small/status.json"))["final"] == "stopped:low_scratch" and (work / "small/small_outputs.tar.gz").exists()


def test_scratch_choice(tmp_path):
    import run_job1 as R
    work = tmp_path / "w"
    p, kind = R.pick_scratch(None, work, kaggle_temp=str(tmp_path / "no_such_dir"))
    assert p == work / "scratch" and kind == "fallback_under_working_dir"
    kt = tmp_path / "kt"; kt.mkdir()
    p, kind = R.pick_scratch(None, work, kaggle_temp=str(kt))
    assert p == kt / "ic041_scratch" and kind == "kaggle_temp"
    assert R.pick_scratch("/x/y", work, kaggle_temp=str(kt)) == (Path("/x/y"), "explicit")
