"""Key names and shapes of the released checkpoint (read remotely from the zip header only; list in evidence/)
against the replica planner and the V-JEPA ViT-L constructor."""
import json, os, sys, types
from pathlib import Path
import pytest
from ic041.planner import PlannerCore

SHAPES = json.load(open(Path(__file__).resolve().parents[1] / "evidence/released_ckpt_state_dict_shapes.json"))
P = "agent._model."


def test_planner_keys_and_shapes_match_released_checkpoint():
    mine = {P + k: list(v.shape) for k, v in PlannerCore().state_dict().items()}
    rel = {k: v for k, v in SHAPES.items() if not k.startswith(P + "image_encoder.") and not k.startswith(P + "image_fc.")}
    assert mine == rel
    assert SHAPES[P + "image_fc.weight"] == [256, 1024] and SHAPES[P + "image_fc.bias"] == [256]


def test_encoder_keys_and_shapes_match_released_checkpoint():
    root = Path(os.environ.get("IC041_DRIVEJEPA_DIR", "/workspace/ic041_work/Drive-JEPA")) / "navsim_v1"
    if not (root / "vjepa2").exists():
        pytest.skip("Drive-JEPA checkout not available")
    try:
        import einops  # noqa: F401
    except ImportError:
        sys.path.append(os.environ.get("IC041_EXTRA_PYDEPS", "/workspace/ic041_work/pydeps"))
        try:
            import einops  # noqa: F401
        except ImportError:
            pytest.skip("einops not installed")
    sys.path.insert(0, str(root))
    try:
        import timm.models.layers  # noqa: F401
    except Exception:
        for n in ("timm", "timm.models"):
            sys.modules[n] = types.ModuleType(n)
        sys.modules["timm.models.layers"] = types.SimpleNamespace(drop_path=lambda x, *a, **k: x)
    import vjepa2.src.models.vision_transformer as vit
    m = vit.vit_large(input_size=(256, 512), num_frames=2, checkpoint_key="target_encoder", img_temporal_dim_size=None,
                      patch_size=16, tubelet_size=2, uniform_power=True, use_rope=True, use_activation_checkpointing=True)
    mine = {P + "image_encoder." + k: list(v.shape) for k, v in m.state_dict().items()}
    rel = {k: v for k, v in SHAPES.items() if k.startswith(P + "image_encoder.")}
    assert mine == rel
