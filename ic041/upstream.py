"""Access to the pinned Drive-JEPA code (commit 548bb82) without NAVSIM / nuPlan installed.

Only inference-time pieces are needed: the V-JEPA ``vision_transformer`` (needs ``einops`` and ``timm``) and, for the
end-to-end check, the released ``DriveJEPAModel`` class. ``nuplan`` (TrajectorySampling), ``navsim.common.enums``
(StateSE2Index) and, if absent, ``timm.models.layers.drop_path`` / ``torchvision.transforms`` are replaced by minimal
stand-ins that implement exactly what these modules use at inference."""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Callable, Optional

import torch


def _mod(name: str, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def navsim_v1_dir(drivejepa_dir: str) -> Path:
    return Path(drivejepa_dir) / "navsim_v1"


def ensure_vjepa_importable(drivejepa_dir: str) -> None:
    """Make ``vjepa2.src.models.vision_transformer`` importable (adds sys.path; stubs ``timm`` drop_path if timm fails)."""
    root = str(navsim_v1_dir(drivejepa_dir))
    if root not in sys.path:
        sys.path.insert(0, root)
    extra = os.environ.get("IC041_EXTRA_PYDEPS")
    if extra and extra not in sys.path:
        sys.path.append(extra)
    try:
        import timm.models.layers  # noqa: F401
    except Exception:  # timm missing or needs an absent torchvision: only drop_path is used (identity at inference)
        for n in [k for k in sys.modules if k == "timm" or k.startswith("timm.")]:
            del sys.modules[n]
        _mod("timm"); _mod("timm.models")
        _mod("timm.models.layers", drop_path=lambda x, *a, **k: x)


def vision_transformer(drivejepa_dir: str):
    ensure_vjepa_importable(drivejepa_dir)
    import vjepa2.src.models.vision_transformer as vit
    return vit


class _TrajectorySampling:
    def __init__(self, num_poses: int = 8, **kw):
        self.num_poses = num_poses


def load_upstream_model_module(drivejepa_dir: str, encoder_provider: Callable[[], torch.nn.Module]):
    """Import the released ``drive_jepa_model.py``. Its ``init_module`` (which would ``torch.load`` the separate 5.13 GB
    initialisation file) is replaced by ``encoder_provider()``; everything else is the released code."""
    ensure_vjepa_importable(drivejepa_dir)
    try:  # use real torchvision when it works; otherwise (or if an earlier stub is broken) install a minimal Normalize
        from torchvision.transforms import Normalize as _N, Compose as _C
        _C([_N((0.0,), (1.0,))])
    except Exception:
        class _Normalize(torch.nn.Module):
            def __init__(self, mean, std):
                super().__init__()
                self.register_buffer("m", torch.tensor(mean).view(1, -1, 1, 1), persistent=False)
                self.register_buffer("s", torch.tensor(std).view(1, -1, 1, 1), persistent=False)
            def forward(self, x):
                return (x - self.m) / self.s
        tv = _mod("torchvision")
        tv.transforms = _mod("torchvision.transforms", Normalize=_Normalize, Compose=lambda ts: torch.nn.Sequential(*ts))
    try:
        import einops  # noqa: F401
    except ImportError as e:
        raise ImportError("einops is required by the released model code") from e
    enum_stub = types.SimpleNamespace(HEADING=2, size=staticmethod(lambda: 3))
    try:
        import nuplan.planning.simulation.trajectory.trajectory_sampling  # noqa: F401
    except Exception:
        for n in ("nuplan", "nuplan.planning", "nuplan.planning.simulation", "nuplan.planning.simulation.trajectory"):
            _mod(n)
        _mod("nuplan.planning.simulation.trajectory.trajectory_sampling", TrajectorySampling=_TrajectorySampling)
    try:  # the released enum uses chained @classmethod @property, which is broken on Python >= 3.13: fall back to the stub
        from navsim.common.enums import StateSE2Index as _real
        ok = isinstance(_real.HEADING, int) and int(_real.size()) == 3
    except Exception:
        ok = False
    if not ok:
        if "navsim" not in sys.modules:
            _mod("navsim"); _mod("navsim.common")
        elif "navsim.common" not in sys.modules:
            _mod("navsim.common")
        _mod("navsim.common.enums", StateSE2Index=enum_stub)
    leaf = "vjepa2.evals.image_classification_frozen.modelcustom.vit_encoder"
    _mod(leaf, init_module=lambda *a, **k: encoder_provider())
    src = navsim_v1_dir(drivejepa_dir) / "navsim/agents/drive_jepa_perception_free/drive_jepa_model.py"
    spec = importlib.util.spec_from_file_location("ic041_upstream_drive_jepa_model", src)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def build_upstream_model(drivejepa_dir: str, encoder: torch.nn.Module, state_dict: dict, image_dim: int = 1024):
    """The released ``DriveJEPAModel`` (front_only, double_image, num_keyval=129) around ``encoder``, loaded with the
    released ``agent._model.*`` tensors. ``image_dim`` is the encoder width (1024 for ViT-L)."""
    mod = load_upstream_model_module(drivejepa_dir, lambda: encoder)
    mod.MODEL_DICT["vit_large"]["dim"] = image_dim
    cwd = os.getcwd()
    os.chdir(navsim_v1_dir(drivejepa_dir))  # the constructor opens ./vjepa2/configs/eval/vitl/in1k.yaml
    try:
        model = mod.DriveJEPAModel(_TrajectorySampling(8), "unused.pt", "vit_large", num_keyval=129, front_only=True,
                                   freeze_encoder=False, double_image=True)
    finally:
        os.chdir(cwd)
    sd = {k[len("agent._model."):]: v for k, v in state_dict.items() if k.startswith("agent._model.")}
    res = model.load_state_dict(sd, strict=True)
    model.eval()
    return model
