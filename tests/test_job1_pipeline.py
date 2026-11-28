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
            "--meta-src", str(world["meta_tgz"]), "--base-url", world["base_url"], "--arch", "tiny", "--allow-cpu", "--no-internet-check",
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
            "--meta-dir", str(world["meta_src"]), "--base-url", world["base_url"], "--arch", "tiny", "--allow-cpu", "--no-internet-check",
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
            "--meta-dir", str(world["meta_src"]), "--base-url", world["base_url"], "--arch", "tiny", "--allow-cpu", "--no-internet-check",
            "--expected-scenes", str(world["n_scenes"]), "--head-mb", "50", "--first-pair-estimate", "10", "--reserve-seconds", "60", "--session-seconds", "3600"]
    assert R.main(argv) == 1
    st = json.load(open(work / "small/status.json"))
    assert st["final"] == "stopped:pairing_failed_at_pair_1" and (work / "small/small_outputs.tar.gz").exists()


def test_resume_from_previous_output_does_not_redo_pairs(world, tmp_path, monkeypatch):
    import hashlib, step0_checks as S, run_job1 as R
    monkeypatch.setattr(S, "item5_preprocessing_tests", lambda *a, **k: {"pass": True, "summary": "stubbed", "criteria": ""})
    def argv(work, extra=()):
        return ["--work", str(work), "--drivejepa-dir", DJ, "--filter-yaml", str(world["filter"]), "--ckpt", str(world["ckpt"]), "--ckpt-sha256", "",
                "--meta-dir", str(world["meta_src"]), "--base-url", world["base_url"], "--arch", "tiny", "--allow-cpu", "--no-internet-check",
                "--expected-scenes", str(world["n_scenes"]), "--head-mb", "50", "--train-n", "300", "--val-n", "30", "--max-pairs", "1",
                "--target-scenes", "50", "--first-pair-estimate", "10", "--reserve-seconds", "60", "--session-seconds", "3600", *extra]
    assert R.main(argv(tmp_path / "A")) == 0
    # a new session starts with an empty working folder; the earlier output is mounted read-only elsewhere
    assert R.main(argv(tmp_path / "B", ["--resume-from", str(tmp_path / "A")])) == 0
    h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert h(tmp_path / "A/private/pair01_meta.json") == h(tmp_path / "B/private/pair01_meta.json")  # copied, not recomputed
    assert "resume: copied" in (tmp_path / "B/small/log.txt").read_text()
    assert json.load(open(tmp_path / "B/small/status.json"))["final"] == "complete"
