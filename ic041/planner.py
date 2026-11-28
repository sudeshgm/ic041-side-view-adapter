"""CPU-runnable replica of the released Drive-JEPA perception-free planner *after* the encoder.

Submodule names equal those of ``DriveJEPAModel`` at Drive-JEPA commit 548bb82 (``image_fc``, ``_status_encoding``,
``_keyval_embedding``, ``_query_embedding``, ``_transformer``, ``_trajectory_head._mlp``) so that released weights
load with ``load_released_state_dict``. The V-JEPA encoder, the 2x2 average pooling and (here) ``image_fc`` are
applied offline: the cached tensors are the 128 x 256 tokens *after* ``image_fc``.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

NUM_POSES = 8
D_MODEL = 256
N_TOK = 128  # 8 x 16 pooled tokens per view
STATUS_DIM = 8


class TrajectoryHead(nn.Module):
    def __init__(self, num_poses: int = NUM_POSES, d_ffn: int = 1024, d_model: int = D_MODEL):
        super().__init__()
        self._num_poses = num_poses
        self._mlp = nn.Sequential(nn.Linear(d_model, d_ffn), nn.ReLU(), nn.Linear(d_ffn, 3))

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        poses = self._mlp(q).reshape(-1, self._num_poses, 3)
        heading = poses[..., 2].tanh() * np.pi
        return torch.cat([poses[..., :2], heading[..., None]], dim=-1)


class PlannerCore(nn.Module):
    """Released planner from cached image tokens. ``num_keyval`` is 129 for the released model."""

    def __init__(self, d_model: int = D_MODEL, d_ffn: int = 1024, num_layers: int = 3, num_head: int = 8,
                 num_keyval: int = N_TOK + 1, num_poses: int = NUM_POSES):
        super().__init__()
        self._status_encoding = nn.Linear(STATUS_DIM, d_model)
        self._keyval_embedding = nn.Embedding(num_keyval, d_model)
        self._query_embedding = nn.Embedding(num_poses, d_model)
        self._transformer = nn.Transformer(d_model=d_model, nhead=num_head, num_encoder_layers=num_layers,
                                           num_decoder_layers=num_layers, dim_feedforward=d_ffn, dropout=0.0,
                                           batch_first=True)
        self._trajectory_head = TrajectoryHead(num_poses, d_ffn, d_model)
        self.num_keyval = num_keyval

    def hidden(self, tokens: torch.Tensor, status: torch.Tensor) -> torch.Tensor:
        """Decoder output H (B, 8, 256) before the trajectory head. ``tokens``: (B, 128, 256) after image_fc."""
        keyval = torch.cat([tokens, self._status_encoding(status)[:, None]], dim=1)
        keyval = keyval + self._keyval_embedding.weight[None, : keyval.shape[1]]
        query = self._query_embedding.weight[None].repeat(tokens.shape[0], 1, 1)
        return self._transformer(src=keyval, tgt=query)

    def head(self, h: torch.Tensor) -> torch.Tensor:
        return self._trajectory_head(h)

    def forward(self, tokens: torch.Tensor, status: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden(tokens, status))


def load_released_state_dict(core: PlannerCore, state_dict: Dict[str, torch.Tensor]) -> Dict[str, list]:
    """Load the planner part of a released checkpoint (``state_dict`` of the Lightning checkpoint).

    Keys look like ``agent._model.<name>``; encoder and ``avg_pool`` keys are ignored; ``image_fc`` is returned
    separately (it is applied offline by the feature extractor).
    """
    prefix_candidates = ("agent._model.", "_model.", "model.", "")
    mine = {}
    extra = {}
    for k, v in state_dict.items():
        for p in prefix_candidates:
            if k.startswith(p):
                name = k[len(p):]
                break
        if name.startswith("image_encoder.") or name.startswith("avg_pool"):
            continue
        if name.startswith("image_fc."):
            extra[name] = v
            continue
        mine[name] = v
    missing, unexpected = core.load_state_dict(mine, strict=False)
    return {"missing": list(missing), "unexpected": list(unexpected), "image_fc": extra}


def l1_length_normalized_loss(pred: torch.Tensor, gt: torch.Tensor, alpha: float = 5.0, eps: float = 1e-6):
    """Verbatim logic of the released ``l1_length_normalized_loss`` (Drive-JEPA perception-free agent)."""
    per_sample_l1 = (pred - gt).abs().mean(dim=[1, 2])
    dxy = gt[:, 1:, :2] - gt[:, :-1, :2]
    arc_len = torch.linalg.norm(dxy, dim=-1).sum(dim=1)
    w = 1.0 / (alpha + arc_len)
    w = w * (w.numel() / (w.sum() + eps))
    return (w * per_sample_l1).mean()
