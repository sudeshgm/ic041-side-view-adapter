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


def pytest_configure(config):
    """Test scratch goes where IC041_TEST_TMP points (default: pytest's own temp folder). Example:
    IC041_TEST_TMP=/workspace/ic041_work/pytest_tmp pytest tests
    The per-run folder under that root is removed when the session ends (see pytest_unconfigure).
    """
    global _OWNED_BASETEMP
    root = os.environ.get("IC041_TEST_TMP")
    if root and not config.option.basetemp:
        os.makedirs(root, exist_ok=True)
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
