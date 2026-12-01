"""Zero-gated pooled side-view adapter (ZG-PSA, pre-registration section 2) and the A5 / LoRA variants."""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

from .planner import D_MODEL, N_TOK, PlannerCore


class AttnPool(nn.Module):
    """K learned queries attend over a view's 128 tokens (multi-head, key/value projections, no output projection)."""

    def __init__(self, k: int, d: int = D_MODEL, heads: int = 8):
        super().__init__()
        self.k, self.heads = k, heads
        self.query = nn.Parameter(torch.randn(k, d) * d ** -0.5)
        self.wk = nn.Linear(d, d)
        self.wv = nn.Linear(d, d)
        self.ln = nn.LayerNorm(d)

    def forward(self, s: torch.Tensor) -> torch.Tensor:  # (B, 128, d) -> (B, K, d)
        b, n, d = s.shape
        s = self.ln(s)
        h = self.heads
        q = self.query.view(1, self.k, h, d // h).transpose(1, 2).expand(b, -1, -1, -1)
        k = self.wk(s).view(b, n, h, d // h).transpose(1, 2)
        v = self.wv(s).view(b, n, h, d // h).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v)  # (B, h, K, d/h)
        return o.transpose(1, 2).reshape(b, self.k, d)


def avg_pool_grid(s: torch.Tensor, rows: int = 2, cols: int = 4) -> torch.Tensor:
    """Fixed average pooling of the 8 x 16 token grid into ``rows x cols`` cells (K = rows*cols). (B,128,d)->(B,K,d)."""
    b, n, d = s.shape
    g = s.view(b, 8, 16, d).permute(0, 3, 1, 2)  # B d 8 16
    g = F.adaptive_avg_pool2d(g, (rows, cols))
    return g.flatten(2).permute(0, 2, 1)


class ZeroGatedSideAdapter(nn.Module):
    """H' = H + g * Delta(H, M), g in R^256 initialised at zero, so the output equals H exactly at initialisation.

    pooling: 'attn' (method, learned queries) or 'avg' (control A3, fixed average pooling with K=8).
    """

    def __init__(self, k: int = 8, d: int = D_MODEL, heads: int = 8, mlp_width: int = 512, pooling: str = "attn"):
        super().__init__()
        assert pooling in ("attn", "avg")
        self.k, self.pooling = k, pooling
        if pooling == "avg":
            assert k == 8, "average-pooling control uses a 2x4 grid (K=8)"
        else:
            self.pool = AttnPool(k, d, heads)  # shared across the two views
        self.view_emb = nn.Parameter(torch.zeros(2, d))
        self.pos_emb = nn.Parameter(torch.zeros(k, d))
        nn.init.normal_(self.view_emb, std=0.02)
        nn.init.normal_(self.pos_emb, std=0.02)
        self.ln_h = nn.LayerNorm(d)
        self.xattn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln_a = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_width), nn.GELU(), nn.Linear(mlp_width, d))
        self.gate = nn.Parameter(torch.zeros(d))

    def memory(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        pooled = []
        for v, s in enumerate((left, right)):
            p = avg_pool_grid(s) if self.pooling == "avg" else self.pool(s)
            pooled.append(p + self.view_emb[v] + self.pos_emb)
        return torch.cat(pooled, dim=1)  # (B, 2K, d)

    def delta(self, h: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        m = self.memory(left, right)
        q = self.ln_h(h)
        a, _ = self.xattn(q, m, m, need_weights=False)
        return a + self.mlp(self.ln_a(a))

    def forward(self, h: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return h + self.gate * self.delta(h, left, right)


class PlannerWithAdapter(nn.Module):
    """Frozen planner core + trainable adapter. Only ``adapter`` parameters require grad."""

    def __init__(self, core: PlannerCore, adapter: ZeroGatedSideAdapter):
        super().__init__()
        self.core, self.adapter = core, adapter
        for p in self.core.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        self.core.eval()  # released planner stays in eval mode (no dropout anyway)
        return self

    def forward(self, tokens3: torch.Tensor, status: torch.Tensor) -> torch.Tensor:
        """tokens3: (B, 3, 128, 256) in the order F0, L0, R0."""
        with torch.no_grad():
            h = self.core.hidden(tokens3[:, 0], status)
        h = self.adapter(h, tokens3[:, 1], tokens3[:, 2])
        return self.core.head(h)


def shuffled_side_tokens(tokens3: torch.Tensor, partner: torch.Tensor) -> torch.Tensor:
    """A4: replace the L0/R0 tokens of sample i with those of sample partner[i]; F0 unchanged."""
    out = tokens3.clone()
    out[:, 1:] = tokens3[partner][:, 1:]
    return out


# ----------------------------------------------------------------------------- A5
class MultiCameraPlanner(nn.Module):
    """A5: planner-only multi-camera upper bound. Key/value sequence = [F0 128, status, L0 128, R0 128] (385 keys);
    the first 129 keyval embeddings are the released ones; the 256 new rows are initialised as copies of the front rows
    (tiled). Trainable: transformer, trajectory head, keyval embeddings. Frozen: status encoding, query embedding
    (and the encoder / pooling / image_fc applied offline)."""

    def __init__(self, core: PlannerCore):
        super().__init__()
        self.core = core
        w = core._keyval_embedding.weight.detach().clone()  # (129, d)
        extra = w[:N_TOK].repeat(2, 1)  # (256, d)
        self.keyval_embedding = nn.Parameter(torch.cat([w, extra], dim=0))
        for p in core.parameters():
            p.requires_grad = False
        for p in list(core._transformer.parameters()) + list(core._trajectory_head.parameters()):
            p.requires_grad = True

    def forward(self, tokens3: torch.Tensor, status: torch.Tensor) -> torch.Tensor:
        c = self.core
        st = c._status_encoding(status)[:, None]
        keyval = torch.cat([tokens3[:, 0], st, tokens3[:, 1], tokens3[:, 2]], dim=1)
        keyval = keyval + self.keyval_embedding[None]
        query = c._query_embedding.weight[None].repeat(tokens3.shape[0], 1, 1)
        return c.head(c._transformer(src=keyval, tgt=query))

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]


# ----------------------------------------------------------------------------- LoRA (A1 / A1b)
class _LoRAParam(nn.Module):
    """Parametrisation W -> W + (alpha/r) * B @ A with B initialised at zero (identity at init)."""

    def __init__(self, out_f: int, in_f: int, r: int, alpha: Optional[float] = None,
                 device=None, dtype=None, like: Optional[torch.Tensor] = None):
        super().__init__()
        if like is not None:
            device = like.device if device is None else device
            dtype = like.dtype if dtype is None else dtype
        self.r = r
        self.scale = (alpha if alpha is not None else float(r)) / r
        self.A = nn.Parameter(torch.empty(r, in_f, device=device, dtype=dtype))
        self.B = nn.Parameter(torch.zeros(out_f, r, device=device, dtype=dtype))
        # In-place init is not supported on meta tensors (used by device-consistency tests).
        if self.A.device.type != "meta":
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        return w + self.scale * (self.B @ self.A)


def _lora_targets(core: PlannerCore) -> List[Tuple[nn.Module, str]]:
    """Every linear weight of the transformer (attention in/out projections, feed-forward) and trajectory head."""
    targets = []
    for root in (core._transformer, core._trajectory_head):
        for m in root.modules():
            if isinstance(m, nn.MultiheadAttention):
                targets.append((m, "in_proj_weight"))
            if isinstance(m, nn.Linear):
                targets.append((m, "weight"))
    return targets


def lora_param_count(core: PlannerCore, r: int) -> int:
    n = 0
    for m, name in _lora_targets(core):
        out_f, in_f = getattr(m, name).shape
        n += r * (out_f + in_f)
    return n


def match_lora_rank(core: PlannerCore, target_params: int, tol: float = 0.10, max_r: int = 64) -> int:
    """Smallest-error rank whose LoRA parameter count is within ``tol`` of ``target_params`` (raises if none)."""
    best = min(range(1, max_r + 1), key=lambda r: abs(lora_param_count(core, r) - target_params))
    if abs(lora_param_count(core, best) - target_params) > tol * target_params:
        raise ValueError(f"no LoRA rank within {tol:.0%} of {target_params} (best r={best}: {lora_param_count(core, best)})")
    return best


def apply_lora(core: PlannerCore, r: int, seed: int = 0) -> List[nn.Parameter]:
    """Freeze ``core`` and attach LoRA parametrisations; returns the trainable LoRA parameters."""
    for p in core.parameters():
        p.requires_grad = False
    params: List[nn.Parameter] = []
    with torch.random.fork_rng(devices=[]):  # do not disturb the caller's global RNG stream
        torch.manual_seed(seed)
        for m, name in _lora_targets(core):
            w = getattr(m, name)
            out_f, in_f = w.shape
            # Place A/B on the same device and dtype as the frozen weight. Creating them on
            # the default (CPU) device while the planner is on CUDA is the Job 3 v3 crash:
            # register_parametrization immediately evaluates w + scale * (B @ A).
            lp = _LoRAParam(out_f, in_f, r, like=w)
            parametrize.register_parametrization(m, name, lp)
            if lp.A.device != w.device or lp.B.device != w.device:
                raise RuntimeError(
                    f"LoRA parameters for {type(m).__name__}.{name} landed on "
                    f"{lp.A.device}/{lp.B.device}, expected {w.device}"
                )
            params += [lp.A, lp.B]
    return params
