"""Equivalence of the PlannerCore replica with the released DriveJEPAModel code (post-encoder part).

Skipped unless the Drive-JEPA checkout (commit 548bb82) is available at $IC041_DRIVEJEPA_DIR
(default /workspace/ic041_work/Drive-JEPA). nuPlan / vjepa2 / navsim imports are stubbed; the V-JEPA encoder is
replaced by a lookup returning fixed tokens, so everything after the encoder runs the upstream code."""
import importlib.util, os, sys, types
sys.path.append(os.environ.get("IC041_EXTRA_PYDEPS", "/workspace/ic041_work/pydeps"))  # einops only
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(os.environ.get("IC041_DRIVEJEPA_DIR", "/workspace/ic041_work/Drive-JEPA"))
SRC = ROOT / "navsim_v1/navsim/agents/drive_jepa_perception_free/drive_jepa_model.py"
pytestmark = pytest.mark.skipif(not SRC.exists(), reason="Drive-JEPA checkout not available")

from ic041.planner import PlannerCore, load_released_state_dict


class _Enc(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.out = None
    def forward(self, x):
        return self.out


def _load_upstream():
    def mod(name, **attrs):
        m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m
    class _TS:  # TrajectorySampling stub
        def __init__(self, n=8): self.num_poses = n
    class _Normalize(torch.nn.Module):
        def __init__(self, mean, std):
            super().__init__(); self.register_buffer("m", torch.tensor(mean).view(1, -1, 1, 1), persistent=False); self.register_buffer("s", torch.tensor(std).view(1, -1, 1, 1), persistent=False)
        def forward(self, x): return (x - self.m) / self.s
    tv = mod("torchvision"); tv.transforms = mod("torchvision.transforms", Normalize=_Normalize, Compose=lambda ts: torch.nn.Sequential(*ts))
    enum_stub = types.SimpleNamespace(HEADING=2, size=staticmethod(lambda: 3))
    mod("nuplan"); mod("nuplan.planning"); mod("nuplan.planning.simulation"); mod("nuplan.planning.simulation.trajectory")
    mod("nuplan.planning.simulation.trajectory.trajectory_sampling", TrajectorySampling=_TS)
    mod("navsim"); mod("navsim.common"); mod("navsim.common.enums", StateSE2Index=enum_stub)
    mod("vjepa2"); mod("vjepa2.evals"); mod("vjepa2.evals.image_classification_frozen"); mod("vjepa2.evals.image_classification_frozen.modelcustom")
    mod("vjepa2.evals.image_classification_frozen.modelcustom.vit_encoder", init_module=lambda *a, **k: _Enc())
    spec = importlib.util.spec_from_file_location("upstream_model", SRC)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m, _TS


def test_matches_upstream_forward_after_encoder():
    up, TS = _load_upstream()
    cwd = os.getcwd(); os.chdir(ROOT / "navsim_v1")
    try:
        torch.manual_seed(0)
        model = up.DriveJEPAModel(TS(8), "unused.pt", "vit_large", num_keyval=129, front_only=True,
                                  freeze_encoder=False, double_image=True)
    finally:
        os.chdir(cwd)
    model.eval()
    B = 4
    tok = torch.randn(B, 16 * 32, 1024)
    model.image_encoder.out = tok
    cam = torch.rand(B, 3, 2, 256, 512)
    status = torch.randn(B, 8)
    with torch.no_grad():
        ref = model(cam, status)["trajectory"]
        # same cached tokens through the replica: avg-pool 16x32 -> 8x16, then image_fc
        grid = tok.view(B, 16, 32, 1024).permute(0, 3, 1, 2)
        pooled = torch.nn.functional.avg_pool2d(grid, 2).flatten(2).permute(0, 2, 1)
        after_fc = model.image_fc(pooled)
        core = PlannerCore().eval()
        sd = {"agent._model." + k: v for k, v in model.state_dict().items()}
        rep = load_released_state_dict(core, sd)
        assert rep["missing"] == [] and rep["unexpected"] == []
        out = core(after_fc, status)
    assert (out - ref).abs().max().item() < 1e-5
