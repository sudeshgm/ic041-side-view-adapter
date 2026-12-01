"""Released Drive-JEPA perception-free model without the separate V-JEPA initialisation file."""
from __future__ import annotations

import copy
import hashlib
import os
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from .data import file_sha256
from .planner import PlannerCore, load_released_state_dict
from .train import is_cuda_device, normalize_device
from .upstream import vision_transformer

CKPT_SHA256 = "982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237"
VITL_PARAMS = 303_885_312
# Same keyword arguments as the pinned configs/eval/vitl/in1k.yaml passes to ``init_module`` (input_size is accepted and
# ignored by the constructor's **kwargs, exactly as in the released code path).
ENC_KWARGS = dict(checkpoint_key="target_encoder", img_temporal_dim_size=None, patch_size=16, tubelet_size=2,
                  uniform_power=True, use_rope=True, use_activation_checkpointing=True)
TINY_KWARGS = dict(patch_size=16, tubelet_size=2, uniform_power=True, use_rope=True, embed_dim=64, depth=2, num_heads=4)


def build_encoder(drivejepa_dir: str, arch: str = "vit_large") -> nn.Module:
    vit = vision_transformer(drivejepa_dir)
    if arch == "vit_large":
        return vit.vit_large(input_size=(256, 512), num_frames=2, **ENC_KWARGS)
    if arch == "tiny":  # CPU stand-in used only by the unit tests
        return vit.VisionTransformer(num_frames=2, **TINY_KWARGS)
    raise ValueError(arch)


@dataclass
class Released:
    encoder32: nn.Module        # fp32 encoder, released weights
    encoder: nn.Module          # encoder used for caching (fp16 on CUDA, fp32 on CPU)
    image_fc: nn.Linear
    core: PlannerCore
    state_dict: Dict[str, torch.Tensor]
    device: object
    n_encoder_params: int
    dim: int

    @torch.no_grad()
    def encode(self, clips: np.ndarray) -> np.ndarray:
        """(B, 3, 2, 256, 512) float32 in [0, 1] -> (B, 128, 256) fp16 tokens after avg-pool and image_fc."""
        dev = normalize_device(self.device)
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1, 1)
        x = (torch.from_numpy(clips).to(dev) - mean) / std
        if is_cuda_device(dev):
            with torch.autocast(device_type=dev.type, dtype=torch.float16):
                f = self.encoder(x.half())
        else:
            f = self.encoder(x)
        b = f.shape[0]
        g = f.float().view(b, 16, 32, self.dim).permute(0, 3, 1, 2)
        g = torch.nn.functional.avg_pool2d(g, 2).flatten(2).permute(0, 2, 1)
        return self.image_fc(g).half().cpu().numpy()


def load_released(ckpt_path: str, drivejepa_dir: str, device="cuda", arch: str = "vit_large",
                  expected_sha256: Optional[str] = CKPT_SHA256) -> Released:
    device = normalize_device(device)
    if expected_sha256:
        got = file_sha256(ckpt_path)
        if got != expected_sha256:
            raise ValueError(f"checkpoint SHA-256 {got} != expected {expected_sha256}")
    sd_all = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]  # hash-verified file; a Lightning checkpoint holds non-tensor metadata
    enc = build_encoder(drivejepa_dir, arch)
    pre = "agent._model.image_encoder."
    enc_sd = {k[len(pre):]: v for k, v in sd_all.items() if k.startswith(pre)}
    enc.load_state_dict(enc_sd, strict=True)
    enc.eval()
    for p in enc.parameters():
        p.requires_grad = False
    dim = sd_all["agent._model.image_fc.weight"].shape[1]
    fc = nn.Linear(dim, 256)
    fc.load_state_dict({"weight": sd_all["agent._model.image_fc.weight"], "bias": sd_all["agent._model.image_fc.bias"]})
    fc.eval().to(device)
    core = PlannerCore()
    rep = load_released_state_dict(core, {k.replace("agent.", "", 1): v for k, v in sd_all.items()})
    assert not rep["missing"] and not rep["unexpected"], rep
    core.eval().to(device)
    n_params = sum(p.numel() for p in enc.parameters())
    enc32 = enc.to(device)
    enc_fast = copy.deepcopy(enc32).half() if is_cuda_device(device) else enc32
    return Released(enc32, enc_fast, fc, core, sd_all, device, n_params, dim)
