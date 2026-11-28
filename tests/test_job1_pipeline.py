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


import hashlib, tarfile
from synth_job1 import serve
from ic041 import netstream as N


@pytest.fixture
def fast_net(monkeypatch):
    monkeypatch.setattr(N, "DEFAULT_RETRY", 0)
    monkeypatch.setattr(N, "DEFAULT_RETRY_DELAY", 1)


def _setup(world):
    import yaml
    from ic041.released import load_released
    from ic041.scene_meta import iter_scenes
    from extract_features import window_log_set
    rel = load_released(str(world["ckpt"]), DJ, "cpu", "tiny", None)
    flt = yaml.safe_load(open(world["filter"]))
    plan = json.load(open(world["plan"]))
    recs = list(iter_scenes(world["meta_src"], sorted(window_log_set(plan, flt["log_names"])), flt["tokens"]))
    return rel, recs, plan


def _all_frames(world):
    """{path: jpeg bytes, archive name} straight from the synthetic archives (independent of the pipeline)."""
    out, where = {}, {}
    for kind in ("current", "history"):
        for n in range(1, 5):
            name = f"navtrain_{kind}_{n}.tgz"
            with tarfile.open(world["root"] / name) as tf:
                for m in tf:
                    if m.isfile():
                        rp = m.name.split("/", 1)[1]; out[rp] = tf.extractfile(m).read(); where[rp] = name
    return out, where


def _expected_tokens(rel, rec, v, frames):
    from ic041.preprocess import crop_resize, decode_rgb, to_model_input
    name = ("F0", "L0", "R0")[v]
    f = lambda p: crop_resize(decode_rgb(frames[p]))
    return rel.encode(to_model_input(f(rec[f"path_{name}_prev"]), f(rec[f"path_{name}"]))[None])[0]


def test_layout_is_unaligned_and_window_pieces_are_the_candidates(world):
    from ic041.windows import candidate_pieces
    L = world["layout"]
    cand = lambda a, b: sorted(f"{p['kind'][:4]}_{p['n']}" for p in candidate_pieces(L, world["logs"][a], world["logs"][b - 1]))
    # logs 4-5: one current archive per run that can hold them (run 1: cur_2, whose range is open at the end; run 2: none), history likewise;
    # hist_1 is a conservative candidate (its range reaches the first log of hist_2)
    assert cand(4, 6) == ["curr_2", "hist_1", "hist_3"]
    assert cand(6, 9) == ["curr_2", "curr_3", "hist_1", "hist_2", "hist_3"]
    # a log equal to the first log of an archive may have started in the previous archive of the run (byte split)
    assert "curr_1" in cand(3, 4) and "curr_2" in cand(3, 4)
    plan = json.load(open(world["plan"]))
    assert {(p["kind"], p["n"]) for p in plan["pieces"]} == {("current", 1), ("current", 2), ("current", 3), ("history", 1), ("history", 2), ("history", 3)}


def test_single_pass_matches_frames_across_unaligned_archives(world, tmp_path, fast_net):
    from extract_features import run_pass
    rel, recs, plan = _setup(world)
    assert len(recs) == world["n_window_scenes"] == 49
    frames, where = _all_frames(world)
    with serve(world["root"]) as S:
        meta, c1 = run_pass(plan["pieces"], recs, rel, tmp_path / "o", tmp_path / "s", tmp_path / "sm", S.url, n_c1=4, retry_wait=0)
        fetched = set(S.gets)
    assert fetched == {f"navtrain_{k}_{n}.tgz" for k, n in (("current", 1), ("current", 2), ("current", 3), ("history", 1), ("history", 2), ("history", 3))}
    assert all(c == 1 for c in S.gets.values())                                   # each archive streamed exactly once
    m = meta["matching"]
    assert meta["n_scenes"] == 49 and meta["n_dropped_missing_frames"] == 0 and m["pass"]
    assert m["log_overlap_fraction"] == 1.0 and m["complete_fraction"] == 1.0 and m["window_logs_history_not_needed"] == 0
    assert meta["archives_verified"] and meta["bytes_streamed"] == sum(p["size"] for p in plan["pieces"])
    assert m["layout_check"]["logs_ascending"] == 6 and m["layout_check"]["first_log_as_planned"] == 6
    amap = json.load(open(tmp_path / "sm/log_archive_map.json"))["log_to_archives"]
    assert amap["log04"] == ["navtrain_current_2.tgz", "navtrain_history_3.tgz"] and amap["log07i"] == ["navtrain_current_3.tgz", "navtrain_history_2.tgz"]
    assert amap["log03"] == ["navtrain_current_1.tgz", "navtrain_current_2.tgz", "navtrain_history_3.tgz"]   # a log split across two archives
    # tokens equal an independent encode of the two frames, wherever they were stored
    z = np.load(tmp_path / "o/pass01_00.npz")
    row = {t: i for i, t in enumerate(z["token"])}
    for tok, why in (("log04_3", "previous frame in a history archive (other run than the current frame's)"),
                     ("log04_6", "previous frame in the same current archive"),
                     ("log03_7", "straddling log: current frame in current_2, previous frame (idx 6) in current_1"),
                     ("log06_5", "previous frame in current_3, history_2 holds only idx 2")):
        rec = next(r for r in recs if r["token"] == tok)
        for v in range(3):
            exp = _expected_tokens(rel, rec, v, frames)
            assert np.array_equal(z["tokens"][row[tok], v], exp), (tok, v, why)
    # the straddling scene really crosses archives
    r7 = next(r for r in recs if r["token"] == "log03_7")
    assert where[r7["path_F0"]] == "navtrain_current_2.tgz" and where[r7["path_F0_prev"]] == "navtrain_current_1.tgz"
    r3 = next(r for r in recs if r["token"] == "log04_3")
    assert where[r3["path_F0_prev"]] == "navtrain_history_3.tgz" and where[r3["path_F0"]] == "navtrain_current_2.tgz"
    assert c1["clips"].shape[0] == 4 and c1["tokens_f0"].shape == (4, 128, 256)
    assert z["tokens"].shape[1:] == (3, 128, 256) and z["front_traj"].shape[1:] == (8, 3)


def test_pass_continues_in_same_session_and_gives_identical_tokens(world, tmp_path, fast_net):
    from extract_features import run_pass
    rel, recs, plan = _setup(world)
    with serve(world["root"]) as S:
        ref, _ = run_pass(plan["pieces"], recs, rel, tmp_path / "o1", tmp_path / "s1", tmp_path / "m1", S.url, retry_wait=0)
        calls = []
        def stop_after_two(p, b):
            calls.append(p); return "time" if len(calls) > 2 else None
        part, c1 = run_pass(plan["pieces"], recs, rel, tmp_path / "o2", tmp_path / "s2", tmp_path / "m2", S.url, retry_wait=0, should_stop=stop_after_two)
        assert part["stopped"] == "time" and part["n_archives_done"] == 2 and c1 is None and not list((tmp_path / "o2").glob("pass01_*"))
        done, _ = run_pass(plan["pieces"], recs, rel, tmp_path / "o2", tmp_path / "s2", tmp_path / "m2", S.url, retry_wait=0)
        assert done["resumed"] and done["n_archives_done"] == 6 and done["n_scenes"] == 49
        assert done["bytes_streamed"] == ref["bytes_streamed"]                      # nothing streamed twice
    a, b = np.load(tmp_path / "o1/pass01_00.npz"), np.load(tmp_path / "o2/pass01_00.npz")
    assert np.array_equal(a["tokens"], b["tokens"]) and list(a["token"]) == list(b["token"])


def test_truncated_attempt_is_rolled_back_retried_and_counted(world, tmp_path, fast_net):
    from extract_features import run_pass
    rel, recs, plan = _setup(world)
    with serve(world["root"], cut=1) as S:     # the first full GET of every archive ends early
        meta, _ = run_pass(plan["pieces"], recs, rel, tmp_path / "o", tmp_path / "s", tmp_path / "m", S.url, retry_wait=0)
    assert all(len(r["attempts"]) == 2 and not r["attempts"][0]["verified"] and r["attempts"][1]["verified"] for r in meta["pieces"].values())
    assert meta["bytes_streamed"] > sum(p["size"] for p in plan["pieces"])           # retried bytes are counted
    assert meta["n_scenes"] == 49 and meta["matching"]["pass"]


def test_curl_retry_duplicate_prefix_is_not_scored(world, tmp_path, monkeypatch):
    from extract_features import run_pass
    monkeypatch.setattr(N, "DEFAULT_RETRY", 2); monkeypatch.setattr(N, "DEFAULT_RETRY_DELAY", 1)
    rel, recs, plan = _setup(world)
    with serve(world["root"], cut=1) as S:
        meta, _ = run_pass(plan["pieces"], recs, rel, tmp_path / "o", tmp_path / "s", tmp_path / "m", S.url, retry_wait=0)
    atts = next(iter(meta["pieces"].values()))["attempts"]
    assert not atts[0]["verified"] and atts[-1]["verified"]      # curl restarted into the pipe: corrupt stream detected, then a clean attempt
    assert meta["n_scenes"] == 49 and meta["archives_verified"]


def test_nonzero_curl_exit_after_complete_read_is_not_scored(world, tmp_path, fast_net):
    from extract_features import run_pass, TruncatedStream
    rel, recs, plan = _setup(world)
    class BadExit(N.CurlStream):
        def finish(self, strict=True):
            info = super().finish(strict=False); info["returncode"] = 92
            raise N.CurlError("curl exit 92: simulated", info)
    with serve(world["root"]) as S:
        with pytest.raises(TruncatedStream) as e:
            run_pass(plan["pieces"], recs, rel, tmp_path / "o", tmp_path / "s", tmp_path / "m", S.url, retry_wait=0, opener=lambda url: BadExit(url))
    h = e.value.attempts[0]
    assert len(e.value.attempts) == 3 and h["size_ok"] and h["sha256_ok"] is True and h["returncode"] == 92 and not h["verified"] and "92" in h["curl_error"]
    assert not list((tmp_path / "o").glob("pass01_*")) and not (tmp_path / "m/log_archive_map.json").exists()


def test_three_failed_attempts_stop_without_scoring(world, tmp_path, fast_net):
    from extract_features import run_pass, TruncatedStream
    rel, recs, plan = _setup(world)
    with serve(world["root"], cut=-1) as S:
        with pytest.raises(TruncatedStream) as e:
            run_pass(plan["pieces"], recs, rel, tmp_path / "o", tmp_path / "s", tmp_path / "m", S.url, retry_wait=0)
        assert sum(S.gets.values()) == 3
    assert e.value.reason == "truncated_stream" and len(e.value.attempts) == 3 and e.value.bytes_streamed > 0 and e.value.bytes_total_pass == e.value.bytes_streamed
    assert not list((tmp_path / "o").glob("pass01_*"))


def test_stream_budget_stops_retries(world, tmp_path, fast_net):
    from extract_features import run_pass, TruncatedStream
    rel, recs, plan = _setup(world)
    with serve(world["root"], cut=-1) as S:
        with pytest.raises(TruncatedStream) as e:
            run_pass(plan["pieces"], recs, rel, tmp_path / "o", tmp_path / "s", tmp_path / "m", S.url, retry_wait=0, budget_bytes=1000)
    assert e.value.reason == "stream_limit" and len(e.value.attempts) == 1


def test_missing_server_size_means_unverified(world, tmp_path, fast_net):
    from extract_features import run_pass, TruncatedStream
    rel, recs, plan = _setup(world)
    def no_head(url):
        raise N.CurlError("HEAD failed")
    with serve(world["root"]) as S:
        with pytest.raises(TruncatedStream) as e:
            run_pass(plan["pieces"], recs, rel, tmp_path / "o", tmp_path / "s", tmp_path / "m", S.url, retry_wait=0, head_fn=no_head, max_attempts=2)
    assert len(e.value.attempts) == 2 and "head" in e.value.attempts[0]["curl_error"] and e.value.bytes_streamed == 0


def test_missing_history_fails_p1_but_scenes_with_both_frames_are_kept(tmp_path_factory, fast_net):
    """History frames absent for most window logs: those logs are unmatched (P1 fails); no frame is guessed (scene idx 3 dropped)."""
    from extract_features import run_pass
    root = tmp_path_factory.mktemp("wm")
    w = make_world(root, drop_history_logs=(1, 2, 4, 5, 6, 7))
    make_ckpt(root / "tiny.ckpt"); w["ckpt"] = root / "tiny.ckpt"
    rel, recs, plan = _setup(w)
    with serve(root) as S:
        meta, _ = run_pass(plan["pieces"], recs, rel, root / "o", root / "s", root / "m", S.url, retry_wait=0)
    m = meta["matching"]
    assert not m["pass"] and not m["criteria"]["P1_window_logs_matched_ge_0.90"] and m["criteria"]["P2_complete_scenes_ge_0.5_of_candidates"]
    assert m["window_logs_matched"] == 1 and meta["n_scenes"] == 49 - 6 and m["missing"]["missing_previous_frames"] == 6 * 3
    assert m["per_log_complete_fraction"]["min"] == 6 / 7


def _argv(work, world, base_url, extra=()):
    return ["--work", str(work), "--drivejepa-dir", DJ, "--filter-yaml", str(world["filter"]), "--ckpt", str(world["ckpt"]), "--ckpt-sha256", "",
            "--meta-dir", str(world["meta_src"]), "--base-url", base_url, "--arch", "tiny", "--allow-cpu", "--no-internet-check", "--min-free-gb", "0", "--min-scratch-gb", "0",
            "--scratch", str(work / "scratch"), "--plan", str(world["plan"]), "--expected-scenes", str(world["n_scenes"]), "--head-mb", "50",
            "--train-n", "30", "--val-n", "6", "--session-seconds", "3600", "--reserve-seconds", "60", "--retry-wait", "0", *extra]


@pytest.fixture
def no_item5(monkeypatch):
    import step0_checks as S
    monkeypatch.setattr(S, "item5_preprocessing_tests", lambda *a, **k: {"pass": True, "summary": "stubbed", "criteria": ""})


def test_orchestrator_end_to_end_and_resume(world, tmp_path, no_item5, fast_net):
    import run_job1 as R
    work = tmp_path / "work"
    with serve(world["root"]) as S:
        assert R.main(_argv(work, world, S.url)) == 0
        gets = dict(S.gets)
        small, private = work / "small", work / "private"
        for f in ("env_report.json", "step0_report.md", "step0_stats.json", "c1.json", "c2.json", "c3.json", "checks.md", "manifest_counts.json", "log_archive_map.json",
                  "manifest_train_tokens.csv", "manifest_val_tokens.csv", "SHA256SUMS.txt", "run_meta.json", "status.json", "status.txt", "small_outputs.tar.gz"):
            assert (small / f).exists(), f
        st = json.load(open(small / "status.json"))
        assert st["final"] == "complete" and st["scenes_total"] == 49 and "step0" in st["phases_done"]
        assert json.load(open(small / "c3.json"))["train_val_log_overlap"] == 0
        assert (small / "small_outputs.tar.gz").stat().st_size < 20 * 2**20
        assert not list(small.glob("*.npz")) and (private / "train_00.npz").exists()      # features stay in the private directory
        checks = (small / "checks.md").read_text()
        assert "single pass: 6/6 archives verified" in checks and "P1 window logs matched 1.0" in checks and "C2 token health" in checks
        assert not any(k.endswith(("_4.tgz",)) for k in gets)                              # archives outside the plan are never read
        # re-running: the finished pass is not redone (no archive of the plan is streamed again)
        m = (private / "pass01_meta.json").stat().st_mtime_ns
        assert R.main(_argv(work, world, S.url)) == 0 and (private / "pass01_meta.json").stat().st_mtime_ns == m
        assert dict(S.gets) == gets


def test_orchestrator_stops_when_no_time(world, tmp_path, no_item5):
    import run_job1 as R
    work = tmp_path / "w2"
    assert R.main(_argv(work, world, world["base_url"], ["--session-seconds", "40", "--reserve-seconds", "50"])) == 1   # stops with status + bundle, no crash
    st = json.load(open(work / "small/status.json"))
    assert st["final"] == "stopped:time" and st["extraction_stop"].startswith("time")
    assert "pass incomplete" in (work / "small/checks.md").read_text() and (work / "small/small_outputs.tar.gz").exists()
    assert not list((work / "private").glob("pass01_*"))


def test_orchestrator_stream_limit(world, tmp_path, no_item5):
    import run_job1 as R
    work = tmp_path / "w2b"
    assert R.main(_argv(work, world, world["base_url"], ["--stream-limit-gb", "0.0001"])) == 1
    st = json.load(open(work / "small/status.json"))
    assert st["final"] == "stopped:stream_limit" and "stream_limit" in st["extraction_stop"]


def test_orchestrator_refuses_without_gpu(world, tmp_path):
    import run_job1 as R
    argv = ["--work", str(tmp_path / "w3"), "--drivejepa-dir", DJ, "--filter-yaml", str(world["filter"]), "--ckpt", str(world["ckpt"]), "--no-internet-check"]
    assert R.main(argv) == 2
    assert json.load(open(tmp_path / "w3/small/status.json"))["final"] == "stopped:no_gpu"


def test_orchestrator_stops_on_matching_failure(tmp_path_factory, no_item5, fast_net):
    import run_job1 as R
    root = tmp_path_factory.mktemp("wm2")
    w = make_world(root, drop_history_logs=(1, 2, 4, 5, 6, 7))
    make_ckpt(root / "tiny.ckpt"); w["ckpt"] = root / "tiny.ckpt"
    work = root / "work"
    assert R.main(_argv(work, w, w["base_url"])) == 1
    st = json.load(open(work / "small/status.json"))
    assert st["final"] == "stopped:matching_failed" and (work / "small/small_outputs.tar.gz").exists()
    assert "FAIL" in (work / "small/checks.md").read_text()


def test_resume_from_previous_output_does_not_redo_the_pass(world, tmp_path, no_item5):
    R = __import__("run_job1")
    assert R.main(_argv(tmp_path / "A", world, world["base_url"])) == 0
    # a new session starts with an empty working folder (and empty scratch); the earlier output is mounted elsewhere
    with serve(world["root"]) as S:
        assert R.main(_argv(tmp_path / "B", world, S.url, ["--resume-from", str(tmp_path / "A")])) == 0
        assert not any(k.startswith("navtrain_") and k not in ("navtrain_history_1.tgz", "navtrain_current_1.tgz") for k in S.gets)   # only Step 0's heads
    h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert h(tmp_path / "A/private/pass01_meta.json") == h(tmp_path / "B/private/pass01_meta.json")
    assert "resume: copied" in (tmp_path / "B/small/log.txt").read_text()
    assert json.load(open(tmp_path / "B/small/status.json"))["final"] == "complete"


def test_orchestrator_truncated_pass_writes_reports_and_tarball(world, tmp_path, no_item5, fast_net):
    """Step 0 reads range requests (never cut); the pass then hits archives that are always cut."""
    import run_job1 as R
    work = tmp_path / "w5b"
    with serve(world["root"], cut=-1) as S:
        rc = R.main(_argv(work, world, S.url))
    st = json.load(open(work / "small/status.json"))
    assert rc == 1 and st["final"] == "stopped:truncated_stream" and st["extraction_stop"] == "truncated_stream"
    f = json.load(open(work / "small/pass01_stream_failure.json"))
    assert f["reason"] == "truncated_stream" and len(f["attempts"]) == 3 and "not scored" in f["note"] and f["bytes_streamed"] > 0
    checks = (work / "small/checks.md").read_text()
    assert "truncated_stream" in checks and "P1/P2 not scored" in checks
    assert not (work / "private/pass01_meta.json").exists()
    with tarfile.open(work / "small/small_outputs.tar.gz") as tf:
        names = tf.getnames()
    assert {"checks.md", "status.json", "pass01_stream_failure.json", "run_meta.json", "env_report.json", "step0_report.md"} <= set(names)


def test_orchestrator_verified_run_counts_bytes(world, tmp_path, no_item5, fast_net):
    import run_job1 as R
    work = tmp_path / "w6"
    with serve(world["root"], cut=1) as S:
        assert R.main(_argv(work, world, S.url)) == 0
    m = json.load(open(work / "private/pass01_meta.json"))
    plan = json.load(open(world["plan"]))
    assert m["n_attempts_total"] == 12 and m["archives_verified"] and m["bytes_streamed"] > sum(p["size"] for p in plan["pieces"])
    assert "single pass: 6/6 archives verified (12 attempts" in (work / "small/checks.md").read_text()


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
                   "--min-free-gb", "0", "--min-scratch-gb", "1e9", "--scratch", str(work / "sc")]) == 2
    assert json.load(open(work / "small/status.json"))["final"] == "stopped:low_scratch" and (work / "small/small_outputs.tar.gz").exists()


def test_scratch_choice(tmp_path):
    import run_job1 as R
    work = tmp_path / "w"
    nokt = str(tmp_path / "no_such_dir")
    tmp_root = tmp_path / "tmproot"; tmp_root.mkdir()
    p, kind = R.pick_scratch(None, work, kaggle_temp=nokt, tmp_root=str(tmp_root))
    assert p == tmp_root / "ic041_scratch" and kind == "tmp"                       # large /tmp (Kaggle: about 2.7 TB free)
    p, kind = R.pick_scratch(None, work, kaggle_temp=nokt, tmp_root=str(tmp_root), min_free_gb=1e9)
    assert p == work / "scratch" and kind == "fallback_under_working_dir"           # /tmp too small -> working dir
    p, kind = R.pick_scratch(None, work, kaggle_temp=nokt, tmp_root=str(tmp_path / "missing"))
    assert p == work / "scratch" and kind == "fallback_under_working_dir"
    kt = tmp_path / "kt"; kt.mkdir()
    p, kind = R.pick_scratch(None, work, kaggle_temp=str(kt), tmp_root=str(tmp_root))
    assert p == kt / "ic041_scratch" and kind == "kaggle_temp"
    assert R.pick_scratch("/x/y", work, kaggle_temp=str(kt)) == (Path("/x/y"), "explicit")


def test_archive_that_differs_from_the_plan_is_not_used(world, tmp_path, fast_net):
    from extract_features import run_pass, TruncatedStream
    rel, recs, plan = _setup(world)
    pieces = [dict(p) for p in plan["pieces"]]
    pieces[0]["sha256_lfs"] = "0" * 64      # the layout evidence no longer matches the server
    with serve(world["root"]) as S:
        with pytest.raises(TruncatedStream) as e:
            run_pass(pieces, recs, rel, tmp_path / "o", tmp_path / "s", tmp_path / "m", S.url, retry_wait=0, max_attempts=2)
    assert e.value.attempts[0]["plan_mismatch"] == "sha256 differs from the plan" and not e.value.attempts[0]["verified"]
