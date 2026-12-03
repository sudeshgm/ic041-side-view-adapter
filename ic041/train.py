"""Training on cached features for arms A1, A1b, A2, A3, A4, A5 (pre-registration section 4).

Loss: released length-normalised L1 (alpha = 5). Optimiser: AdamW + cosine schedule. Hyper-parameters are selected
on the validation split by L1 only; navtest is never touched here.
"""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from .adapter import (MultiCameraPlanner, PlannerWithAdapter, ZeroGatedSideAdapter, apply_lora, match_lora_rank,
                      shuffled_side_tokens)
from .data import driving_command_index, shuffled_partner
from .planner import PlannerCore, l1_length_normalized_loss

ARMS = ("A0", "A1", "A1b", "A2", "A3", "A4", "A5")


@dataclass
class TrainConfig:
    arm: str
    seed: int = 0
    lr: float = 1e-3
    epochs: int = 20
    batch_size: int = 128
    weight_decay: float = 0.0
    k: int = 8
    lora_rank: Optional[int] = None  # A1; A1b uses 4x
    device: object = "cpu"  # str or torch.device; normalised to torch.device in train/predict
    amp_bf16: bool = False
    log_every: int = 0
    gate_lr_mult: float = 1.0  # learning-rate multiplier for the adapter gate (adapter arms only)


def build_model(core: PlannerCore, cfg: TrainConfig, adapter_params: Optional[int] = None):
    """Return (model, trainable_parameters). ``core`` is deep-copied so that arms do not share state."""
    core = copy.deepcopy(core)
    torch.manual_seed(cfg.seed)
    if cfg.arm == "A0":
        m = _FrontOnly(core)
        return m, []
    if cfg.arm in ("A1", "A1b"):
        r = cfg.lora_rank if cfg.lora_rank is not None else match_lora_rank(core, adapter_params)
        r = r * 4 if cfg.arm == "A1b" else r
        params = apply_lora(core, r, seed=cfg.seed)
        return _FrontOnly(core), params
    d = core._query_embedding.weight.shape[1]
    if cfg.arm in ("A2", "A4"):
        m = PlannerWithAdapter(core, ZeroGatedSideAdapter(k=cfg.k, d=d, pooling="attn"))
        return m, list(m.adapter.parameters())
    if cfg.arm == "A3":
        m = PlannerWithAdapter(core, ZeroGatedSideAdapter(k=8, d=d, pooling="avg"))
        return m, list(m.adapter.parameters())
    if cfg.arm == "A5":
        m = MultiCameraPlanner(core)
        return m, m.trainable_parameters()
    raise ValueError(cfg.arm)


class _FrontOnly(nn.Module):
    def __init__(self, core: PlannerCore):
        super().__init__()
        self.core = core

    def forward(self, tokens3: torch.Tensor, status: torch.Tensor) -> torch.Tensor:
        return self.core(tokens3[:, 0], status)


def count(params) -> int:
    return int(sum(p.numel() for p in params))


def normalize_device(device) -> torch.device:
    """Canonical torch.device for comparisons and .to().

    ``torch.device("cuda")`` is not equal to ``torch.device("cuda:0")``, even when
    they name the same physical GPU (Job 3 v4: assert_on_device saw cuda:0 vs cuda).
    A bare cuda device is therefore pinned to ``cuda:<current_device>``. CPU is left
    unchanged. Accepts a string, a torch.device, or None (CPU).
    """
    if device is None:
        dev = torch.device("cpu")
    elif isinstance(device, torch.device):
        dev = device
    else:
        dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        idx = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
        dev = torch.device("cuda", idx)
    return dev


def is_cuda_device(device) -> bool:
    return normalize_device(device).type == "cuda"


def module_device(model: nn.Module) -> torch.device:
    """Device of the first parameter or buffer (CPU if the module is empty)."""
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def assert_on_device(model: nn.Module, device) -> torch.device:
    """Raise if any parameter or buffer is not on the normalised ``device``."""
    want = normalize_device(device)
    for name, p in model.named_parameters():
        if p.device != want:
            raise RuntimeError(f"parameter {name} is on {p.device}, expected {want}")
    for name, b in model.named_buffers():
        if b.device != want:
            raise RuntimeError(f"buffer {name} is on {b.device}, expected {want}")
    return want


def train_config_dict(cfg: TrainConfig) -> dict:
    d = asdict(cfg)
    if isinstance(d.get("device"), torch.device):
        d["device"] = str(d["device"])
    return d


def _to_t(d: Dict[str, np.ndarray], device: str):
    return (torch.from_numpy(d["tokens"]), torch.from_numpy(d["status"]).float(), torch.from_numpy(d["gt"]).float())


@torch.no_grad()
def predict(model: nn.Module, data: Dict[str, np.ndarray], cfg: TrainConfig, batch_size: int = 512) -> np.ndarray:
    """Trajectories (N, 8, 3) float32 for all scenes of ``data``. For A4 the shuffled partner rule is applied."""
    model.eval()
    cfg.device = normalize_device(cfg.device)
    tok, st, _ = _to_t(data, cfg.device)
    partner = None
    if cfg.arm == "A4":
        partner = torch.from_numpy(shuffled_partner(data["log_name"], driving_command_index(data["status"]), cfg.seed))
    out = []
    for i in range(0, len(st), batch_size):
        t = tok[i:i + batch_size].to(cfg.device).float()
        if partner is not None:
            tt = tok[partner[i:i + batch_size]].to(cfg.device).float()
            t = t.clone(); t[:, 1:] = tt[:, 1:]
        # PDM export and numpy analysis require host memory: move off the accelerator first.
        out.append(model(t, st[i:i + batch_size].to(cfg.device)).float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def eval_loss(model, data, cfg: TrainConfig) -> float:
    pred = torch.from_numpy(predict(model, data, cfg))
    gt = torch.from_numpy(data["gt"]).float()
    return float(l1_length_normalized_loss(pred, gt))


def train(core: PlannerCore, train_data: Dict[str, np.ndarray], val_data: Dict[str, np.ndarray], cfg: TrainConfig,
          adapter_params: Optional[int] = None, *,
          resume_state: Optional[Dict] = None,
          after_epoch: Optional[Callable] = None) -> Dict:
    """Train one arm/seed. Returns dict with model, history, trainable parameter count and best-epoch state.

    ``resume_state`` continues a seed interrupted mid-arm (opt / scheduler / generator /
    history / best weights). ``after_epoch(state)`` is called after each finished epoch
    so the caller can atomically persist that state.
    """
    cfg.device = normalize_device(cfg.device)
    model, params = build_model(core, cfg, adapter_params)
    # Adapter, LoRA, gate and any new buffers must follow the planner after wrapping.
    # The optimiser is created only after this move so its state lives on the same device.
    model.to(cfg.device)
    assert_on_device(model, cfg.device)
    hist: List[Dict] = []
    if not params:  # A0: nothing to train
        hist.append({"epoch": 0, "val_l1": eval_loss(model, val_data, cfg)})
        return {"model": model, "history": hist, "n_trainable": 0, "cfg": train_config_dict(cfg)}
    if resume_state:
        sd = resume_state.get("model_state") or resume_state.get("state_dict")
        if sd:
            model.load_state_dict(sd)
            model.to(cfg.device)
            assert_on_device(model, cfg.device)
        hist = list(resume_state.get("history") or [])
    gate = [p for n_, p in model.named_parameters() if n_.endswith("adapter.gate")]
    gate_ids = {id(p) for p in gate}
    rest = [p for p in params if id(p) not in gate_ids]
    groups = [{"params": rest, "lr": cfg.lr}] + ([{"params": gate, "lr": cfg.lr * cfg.gate_lr_mult}] if gate else [])
    opt = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    n = len(train_data["status"])
    steps_per_epoch = max(1, math.ceil(n / cfg.batch_size))
    total = steps_per_epoch * cfg.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    if resume_state and resume_state.get("opt_state") is not None:
        opt.load_state_dict(resume_state["opt_state"])
    if resume_state and resume_state.get("sched_state") is not None:
        sched.load_state_dict(resume_state["sched_state"])
    tok, st, gt = _to_t(train_data, cfg.device)
    partner = None
    if cfg.arm == "A4":
        partner = torch.from_numpy(shuffled_partner(train_data["log_name"], driving_command_index(train_data["status"]), cfg.seed))
    g = torch.Generator().manual_seed(cfg.seed)
    if resume_state and resume_state.get("generator_state") is not None:
        g.set_state(resume_state["generator_state"])
    start_ep = int(resume_state.get("epoch", 0)) if resume_state else 0  # finished epoch count
    if resume_state and "best_state" in resume_state and resume_state["best_state"] is not None:
        best = (float(resume_state.get("best_val", float("inf"))),
                resume_state["best_state"],
                int(resume_state.get("best_epoch", -1)))
    else:
        best = (float("inf"), None, -1)
    for ep in range(start_ep, cfg.epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        t0, run = time.time(), 0.0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            t = tok[idx].to(cfg.device).float()
            if partner is not None:
                t = t.clone(); t[:, 1:] = tok[partner[idx]][:, 1:].to(cfg.device).float()
            with torch.autocast(device_type=cfg.device.type, dtype=torch.bfloat16,
                                enabled=cfg.amp_bf16 and is_cuda_device(cfg.device)):
                pred = model(t, st[idx].to(cfg.device))
            loss = l1_length_normalized_loss(pred.float(), gt[idx].to(cfg.device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            run += float(loss.detach()) * len(idx)
        v = eval_loss(model, val_data, cfg)
        hist.append({"epoch": ep + 1, "train_l1": run / n, "val_l1": v, "sec": time.time() - t0})
        if v < best[0]:
            best = (v, {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}, ep + 1)
        if after_epoch is not None:
            after_epoch({
                "arm": cfg.arm,
                "seed": int(cfg.seed),
                "epoch": ep + 1,
                "history": list(hist),
                "model_state": {k: x.detach().cpu().clone() for k, x in model.state_dict().items()},
                "best_state": best[1],
                "best_val": best[0],
                "best_epoch": best[2],
                "opt_state": opt.state_dict(),
                "sched_state": sched.state_dict(),
                "generator_state": g.get_state(),
                "adapter_params": adapter_params,
                "cfg": train_config_dict(cfg),
            })
    if best[1] is not None:
        model.load_state_dict(best[1])  # best validation epoch (L1 only); tensors were stored on CPU
        model.to(cfg.device)
        assert_on_device(model, cfg.device)
    return {"model": model, "history": hist, "n_trainable": count(params), "best_epoch": best[2], "cfg": train_config_dict(cfg)}


# Frozen PREREG.md §2: g_lr ∈ {1, 10} is a multiplier on the base LR, applied to the gate of A2, A3, A4 only.
GATE_LR_ARMS = ("A2", "A3", "A4")
GATE_LR_MULTS = (1.0, 10.0)


def gate_lr_mults_for(arm: str):
    """PREREG §2: the gate-LR multiplier grid applies only to A2, A3 and A4."""
    return GATE_LR_MULTS if arm in GATE_LR_ARMS else (1.0,)


def select_lr(core, train_data, val_data, base_cfg: TrainConfig, lrs=(3e-4, 1e-3, 3e-3),
              gate_lr_mults=None, adapter_params=None) -> Dict:
    """Pick learning-rate hyperparameters with the lowest validation L1 (seed 0 only, never navtest).

    The base LR is chosen from ``lrs`` (PREREG §4: {3e-4, 1e-3, 3e-3}). For A2, A3 and A4 the
    grid also includes the gate learning-rate multiplier g_lr ∈ {1, 10} applied to the gate
    (PREREG §2), so those arms try each (lr, g_lr) pair. Other arms keep gate_lr_mult = 1.
    """
    if gate_lr_mults is None:
        gate_lr_mults = gate_lr_mults_for(base_cfg.arm)
    base_cfg.device = normalize_device(base_cfg.device)
    by_hparams = []
    res = {}
    best = None
    best_g = 1.0
    best_val = None
    by_lr = {}
    for lr in lrs:
        for g in gate_lr_mults:
            c = TrainConfig(**{**asdict(base_cfg), "lr": lr, "gate_lr_mult": float(g)})
            r = train(core, train_data, val_data, c, adapter_params)
            val = min(h["val_l1"] for h in r["history"])
            by_hparams.append({"lr": float(lr), "gate_lr_mult": float(g), "val_l1": float(val)})
            res[(float(lr), float(g))] = float(val)
            if lr not in by_lr or val < by_lr[lr]:
                by_lr[lr] = float(val)
            if best_val is None or val < best_val:
                best_val = val
                best = lr
                best_g = float(g)
    return {
        "best_lr": best,
        "best_gate_lr_mult": float(best_g),
        "val_l1_by_lr": by_lr,
        "val_l1_by_hparams": by_hparams,
    }
