import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:  # shared CPU box: avoid thread oversubscription slowing the tiny test models
    import torch
    torch.set_num_threads(1)
except ImportError:
    pass

_OWNED_BASETEMP = None
_STALE_MIN_AGE_S = 600


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def sweep_stale_run_dirs(root, min_age_s=_STALE_MIN_AGE_S, now=None):
    """Remove IC041_TEST_TMP/run_<pid> folders left by sessions that were killed before
    pytest_unconfigure ran. Only run_<digits> folders whose process is gone and that are older
    than min_age_s are removed; the root and any other entry are left alone. Returns removed paths."""
    import time
    now = time.time() if now is None else now
    removed = []
    try:
        entries = list(os.scandir(root))
    except FileNotFoundError:
        return removed
    for e in entries:
        name = e.name
        if not (name.startswith("run_") and name[4:].isdigit()) or not e.is_dir(follow_symlinks=False):
            continue
        pid = int(name[4:])
        if pid == os.getpid() or _pid_alive(pid):
            continue
        try:
            if now - e.stat(follow_symlinks=False).st_mtime < min_age_s:
                continue
        except FileNotFoundError:
            continue
        shutil.rmtree(e.path, ignore_errors=True)
        removed.append(e.path)
    return removed


def pytest_configure(config):
    """Test scratch goes where IC041_TEST_TMP points (default: pytest's own temp folder). Example:
    IC041_TEST_TMP=/workspace/ic041_work/pytest_tmp pytest tests
    The per-run folder under that root is removed when the session ends (see pytest_unconfigure).
    A session that is killed never reaches pytest_unconfigure, so stale run_<pid> folders from
    dead processes are swept at the start of the next session.
    """
    global _OWNED_BASETEMP
    root = os.environ.get("IC041_TEST_TMP")
    if root and not config.option.basetemp:
        os.makedirs(root, exist_ok=True)
        sweep_stale_run_dirs(root)
        _OWNED_BASETEMP = os.path.join(root, f"run_{os.getpid()}")
        config.option.basetemp = _OWNED_BASETEMP


def pytest_unconfigure(config):
    """Remove only this session's IC041_TEST_TMP/run_<pid> folder. Leave the root and any other run_* alone."""
    global _OWNED_BASETEMP
    path = _OWNED_BASETEMP
    _OWNED_BASETEMP = None
    if not path:
        return
    base = getattr(config.option, "basetemp", None)
    if base and os.path.abspath(base) != os.path.abspath(path):
        return
    if os.path.basename(path).startswith("run_") and os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=False)
