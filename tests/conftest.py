import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:  # shared CPU box: avoid thread oversubscription slowing the tiny test models
    import torch
    torch.set_num_threads(1)
except ImportError:
    pass


def pytest_configure(config):
    """Test scratch goes where IC041_TEST_TMP points (default: pytest's own temp folder). Example:
    IC041_TEST_TMP=/workspace/ic041_work/pytest_tmp pytest tests"""
    import os
    root = os.environ.get("IC041_TEST_TMP")
    if root and not config.option.basetemp:
        os.makedirs(root, exist_ok=True)
        config.option.basetemp = os.path.join(root, f"run_{os.getpid()}")
