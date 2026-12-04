"""The IC041_TEST_TMP per-run folder must not be left behind after a session."""
import os
import subprocess
import sys
from pathlib import Path


def test_ic041_test_tmp_run_dir_removed_after_session(tmp_path):
    root = tmp_path / "pytest_tmp"
    root.mkdir()
    marker = tmp_path / "t_one.py"
    marker.write_text("def test_ok(tmp_path):\n    (tmp_path / 'x').write_text('1')\n")
    env = dict(os.environ)
    env["IC041_TEST_TMP"] = str(root)
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(marker), "-p", "no:cacheprovider"],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    leftover = list(root.iterdir())
    assert leftover == [], leftover


def test_unconfigure_does_not_remove_foreign_run_dir(tmp_path, monkeypatch):
    import conftest as C
    root = tmp_path / "pytest_tmp"
    foreign = root / "run_1"
    foreign.mkdir(parents=True)
    (foreign / "keep").write_text("y")
    own = root / "run_999999"
    own.mkdir()
    monkeypatch.setattr(C, "_OWNED_BASETEMP", str(own))

    class Opt:
        basetemp = str(own)

    class Cfg:
        option = Opt()

    C.pytest_unconfigure(Cfg())
    assert not own.exists()
    assert (foreign / "keep").read_text() == "y"


def test_sweep_removes_dead_old_run_dirs_only(tmp_path):
    import conftest as C
    root = tmp_path / "pytest_tmp"
    root.mkdir()
    dead = root / "run_999999999"
    dead.mkdir()
    (dead / "f").write_text("x")
    alive = root / f"run_{os.getpid()}"
    alive.mkdir()
    other = root / "item2_path_targets"
    other.mkdir()
    recent_dead = root / "run_999999998"
    recent_dead.mkdir()
    old = 1_000_000.0
    os.utime(dead, (old, old))
    removed = C.sweep_stale_run_dirs(str(root), min_age_s=600, now=old + 3600)
    assert removed == [str(dead)]
    assert not dead.exists()
    assert alive.exists() and other.exists()
    # recent_dead has a current mtime, which is in the future relative to `now`, so it stays
    assert recent_dead.exists()
