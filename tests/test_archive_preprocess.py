import io, os, sys, tarfile, types, importlib.util
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from ic041.archive import scan, relpath
from ic041 import preprocess as P


def _jpeg(h=1080, w=1920, seed=0):
    rng = np.random.default_rng(seed)
    a = (rng.random((h // 8, w // 8, 3)) * 255).astype(np.uint8)
    a = np.kron(a, np.ones((8, 8, 1), np.uint8))
    b = io.BytesIO(); Image.fromarray(a).save(b, format="JPEG", quality=90); return b.getvalue(), np.array(Image.open(io.BytesIO(b.getvalue())))


def _targz(tmp_path, top):
    p = tmp_path / "a.tgz"
    with tarfile.open(p, "w:gz") as tf:
        d = tarfile.TarInfo(top); d.type = tarfile.DIRTYPE; tf.addfile(d)
        for log in ("logA", "logB"):
            for cam in ("CAM_F0", "CAM_L0", "CAM_B0"):
                for i in range(2):
                    data, _ = _jpeg(64, 64, i)
                    ti = tarfile.TarInfo(f"{top}/{log}/{cam}/h{i}.jpg"); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
    return p


@pytest.mark.parametrize("top", ["current_split_1", "navtrain_history_4"])
def test_scan_inventory_and_selection(tmp_path, top):
    p = _targz(tmp_path, top)
    got = {}
    with open(p, "rb") as f:
        inv = scan(f, {"logA/CAM_F0/h1.jpg", "logB/CAM_L0/h0.jpg", "logZ/none.jpg"}, lambda r, b: got.__setitem__(r, len(b)))
    assert inv["logs"] == ["logA", "logB"] and inv["camera_counts"]["CAM_F0"] == 4 and inv["hits"] == 2
    assert set(got) == {"logA/CAM_F0/h1.jpg", "logB/CAM_L0/h0.jpg"} and not inv["truncated"]
    assert relpath(f"{top}/logA/CAM_F0/h1.jpg") == "logA/CAM_F0/h1.jpg"


def test_scan_truncated_stream_does_not_raise(tmp_path):
    p = _targz(tmp_path, "current_split_1")
    raw = p.read_bytes()[: len(p.read_bytes()) // 2]
    inv = scan(io.BytesIO(raw))
    assert inv["truncated"] and inv["n_members"] > 0


def test_crop_resize_shapes_and_rows():
    _, img = _jpeg(1080, 1920, 3)
    out = P.crop_resize(img)
    assert out.shape == (256, 512, 3) and out.dtype == np.uint8
    clip = P.to_model_input(out, out)
    assert clip.shape == (3, 2, 256, 512) and clip.dtype == np.float32 and 0 <= clip.min() and clip.max() <= 1


UP = Path(os.environ.get("IC041_DRIVEJEPA_DIR", "/workspace/ic041_work/Drive-JEPA")) / "navsim_v1/navsim/agents/drive_jepa_perception_free/drive_jepa_features.py"


@pytest.mark.skipif(not UP.exists(), reason="Drive-JEPA checkout not available")
def test_preprocessing_equals_upstream_front_only_builder():
    import torch
    def mod(name, **attrs):
        m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m
    class _ToTensor:
        def __call__(self, a): return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).float() / 255.0
    tv = mod("torchvision"); tv.transforms = mod("torchvision.transforms", ToTensor=_ToTensor, Normalize=object, Compose=object)
    class _B:  # abstract builder stub
        pass
    mod("navsim"); mod("navsim.common"); mod("navsim.common.dataclasses", AgentInput=object, Scene=object, Annotations=object)
    mod("navsim.planning"); mod("navsim.planning.training")
    mod("navsim.planning.training.abstract_feature_target_builder", AbstractFeatureBuilder=_B, AbstractTargetBuilder=_B)
    spec = importlib.util.spec_from_file_location("up_feat", UP); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    _, f_prev = _jpeg(1080, 1920, 1); _, f_cur = _jpeg(1080, 1920, 2)
    cam = lambda im: types.SimpleNamespace(cam_f0=types.SimpleNamespace(image=im))
    t1, t2 = m.DriveJEPAFeatureDIBuilder(front_only=True)._get_camera_feature(types.SimpleNamespace(cameras=[cam(f_prev), cam(f_cur)]))
    mine = P.to_model_input(P.crop_resize(f_prev), P.crop_resize(f_cur))  # [3, 2, H, W]
    assert np.array_equal(mine[:, 1], t1.numpy()) and np.array_equal(mine[:, 0], t2.numpy())


@pytest.mark.parametrize("top", [
    "openscene-v1.1/sensor_blobs/test",
    "openscene-v1.1/sensor_blobs/test/",
])
def test_relpath_strips_openscene_test_prefix(top):
    name = f"{top.rstrip('/')}/2021.06.03.13.55.17_veh-35_02419_02561/CAM_F0/eb29ca79f96851e1.jpg"
    assert relpath(name) == "2021.06.03.13.55.17_veh-35_02419_02561/CAM_F0/eb29ca79f96851e1.jpg"


def test_scan_selects_needed_members_under_openscene_test_prefix(tmp_path):
    p = _targz(tmp_path, "openscene-v1.1/sensor_blobs/test")
    got = {}
    with open(p, "rb") as f:
        inv = scan(f, {"logA/CAM_F0/h1.jpg", "logB/CAM_L0/h0.jpg"}, lambda r, b: got.__setitem__(r, len(b)))
    assert inv["logs"] == ["logA", "logB"] and inv["hits"] == 2
    assert set(got) == {"logA/CAM_F0/h1.jpg", "logB/CAM_L0/h0.jpg"}
