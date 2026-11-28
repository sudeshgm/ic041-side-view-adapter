"""The released encoder architecture builds from the pinned code with no initialisation file and maps a 2-frame
256x512 clip to 512 tokens (16 x 32) of width 1024; side crops are resized to the same 256x512, so shapes are identical."""
import os, sys, types
from pathlib import Path
import pytest

ROOT = Path(os.environ.get("IC041_DRIVEJEPA_DIR", "/workspace/ic041_work/Drive-JEPA")) / "navsim_v1"
pytestmark = pytest.mark.skipif(not (ROOT / "vjepa2").exists(), reason="Drive-JEPA checkout not available")


def test_encoder_constructor_without_checkpoint_and_token_shape():
    import torch
    sys.path.insert(0, str(ROOT)); sys.path.append(os.environ.get("IC041_EXTRA_PYDEPS", "/workspace/ic041_work/pydeps"))
    try:
        import einops  # noqa: F401
    except ImportError:
        pytest.skip("einops not installed")
    def mod(n, **a):
        m = types.ModuleType(n); m.__dict__.update(a); sys.modules[n] = m; return m
    if "timm" not in sys.modules:
        try:
            import timm.models.layers  # noqa: F401
        except Exception:
            mod("timm"); mod("timm.models"); mod("timm.models.layers", drop_path=lambda x, *a, **k: x)  # inference only
    import vjepa2.src.models.vision_transformer as vit
    m = vit.vit_large(input_size=(256, 512), num_frames=2, checkpoint_key="target_encoder", img_temporal_dim_size=None,
                      patch_size=16, tubelet_size=2, uniform_power=True, use_rope=True, use_activation_checkpointing=True).eval()
    assert 303e6 < sum(p.numel() for p in m.parameters()) < 305e6
    assert list(m.state_dict())[0] == "patch_embed.proj.weight"
    with torch.no_grad():
        o = m(torch.zeros(1, 3, 2, 256, 512))
    assert tuple(o.shape) == (1, 512, 1024)
