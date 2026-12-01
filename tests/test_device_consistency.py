"""Device consistency for Job 3 training, eval and the LoRA attach path (v3 crash)."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
import torch.nn as nn

from ic041.adapter import _LoRAParam, apply_lora
from ic041.planner import PlannerCore
from ic041.train import TrainConfig, assert_on_device, build_model, eval_loss, normalize_device, predict, train
from tools.run_job3 import synthetic_job3_shards


ARMS = ("A0", "A1", "A1b", "A2", "A3", "A4", "A5")


def _small_core():
    torch.manual_seed(0)
    return PlannerCore(d_model=64, d_ffn=128, num_layers=1, num_head=4).eval()


def _data(n=8, seed=0, d=64):
    return synthetic_job3_shards(n, seed, "dv", n_tok=128, d_model=d)


def _collect_forward_devices(model, fn):
    """Run ``fn`` with forward hooks; return devices seen on tensor inputs and outputs."""
    seen = set()

    def hook(_mod, inputs, output):
        def walk(x):
            if torch.is_tensor(x):
                seen.add(x.device)
            elif isinstance(x, (tuple, list)):
                for y in x:
                    walk(y)
            elif isinstance(x, dict):
                for y in x.values():
                    walk(y)
        walk(inputs)
        walk(output)

    handles = [m.register_forward_hook(hook) for m in model.modules()]
    try:
        fn()
    finally:
        for h in handles:
            h.remove()
    return seen


def test_legacy_lora_allocation_mismatches_a_non_cpu_base_weight():
    """The Job 3 v3 crash: A/B were allocated on the default device (CPU) while W was not."""
    w = torch.zeros(8, 8, device="meta")
    # Old _LoRAParam used torch.empty / torch.zeros without device= / like=.
    A = torch.empty(2, 8)
    B = torch.zeros(8, 2)
    assert A.device.type == "cpu" and B.device.type == "cpu"
    assert w.device.type == "meta"
    with pytest.raises(RuntimeError, match="device"):
        w + (B @ A)


def test_apply_lora_places_new_params_on_the_base_weight_device():
    """apply_lora must follow the frozen planner, including a non-CPU / meta device (the v3 gap)."""
    core = PlannerCore().eval()
    core_meta = copy.deepcopy(core).to("meta")
    base_devices = {p.device for p in core_meta.parameters()}
    assert base_devices == {torch.device("meta")}
    params = apply_lora(core_meta, r=1, seed=0)
    assert params, "expected LoRA parameters"
    for p in params:
        assert p.device.type == "meta", p.device
    # Parametrized weights stay on meta (no CPU fallback).
    for name, p in core_meta.named_parameters():
        assert p.device.type == "meta", (name, p.device)


def test_each_arm_train_and_eval_step_stays_on_one_device():
    device = torch.device("cpu")
    core = _small_core()
    train_data, val_data = _data(8, 1), _data(8, 2)
    for arm in ARMS:
        cfg = TrainConfig(arm=arm, seed=0, lr=1e-3, epochs=1, batch_size=4,
                          lora_rank=2, device=str(device), amp_bf16=False)
        result = train(core, train_data, val_data, cfg, adapter_params=1000)
        model = result["model"]
        assert_on_device(model, device)
        # One more eval step with hooks watching every submodule's tensors.
        seen = _collect_forward_devices(
            model, lambda m=model, c=cfg: predict(m, val_data, c, batch_size=4)
        )
        assert seen == {device}, (arm, seen)
        # And a train-mode forward after placement (A0 has no grads).
        model.eval() if arm == "A0" else model.train()
        batch = {
            "tokens": torch.from_numpy(train_data["tokens"][:4]).float().to(device),
            "status": torch.from_numpy(train_data["status"][:4]).float().to(device),
        }
        seen2 = _collect_forward_devices(model, lambda: model(batch["tokens"], batch["status"]))
        assert seen2 == {device}, (arm, seen2)
        if arm != "A0":
            # eval_loss goes through predict (.cpu() before numpy) then CPU L1.
            assert isinstance(eval_loss(model, val_data, cfg), float)


def test_lora_param_like_tensor_follows_dtype_and_device():
    w = torch.zeros(6, 4, dtype=torch.float64)
    lp = _LoRAParam(6, 4, 2, like=w)
    assert lp.A.device == w.device and lp.B.device == w.device
    assert lp.A.dtype == w.dtype and lp.B.dtype == w.dtype


def test_normalize_device_cuda_bare_equals_indexed_and_cpu_unchanged(monkeypatch):
    """Bare 'cuda' must equal cuda:<current_device>; already-indexed and CPU are left as-is."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    bare = normalize_device("cuda")
    indexed = normalize_device("cuda:0")
    already = normalize_device(torch.device("cuda:0"))
    assert bare == torch.device("cuda:0")
    assert bare == indexed == already
    assert bare != torch.device("cuda")  # the v4 mismatch: un-normalised cuda != cuda:0
    # A different index is preserved even if current_device is 0.
    assert normalize_device("cuda:1") == torch.device("cuda:1")
    assert normalize_device(torch.device("cuda:1")) == torch.device("cuda:1")
    cpu = normalize_device("cpu")
    assert cpu == torch.device("cpu") and cpu.index is None
    assert normalize_device(torch.device("cpu")) == torch.device("cpu")
    assert normalize_device(None) == torch.device("cpu")


def test_assert_on_device_accepts_cuda0_param_when_job_device_is_cuda(monkeypatch):
    """Job device 'cuda' must accept parameters on cuda:0 (the v4 smoke failure). CPU-only box: mock CUDA."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    class _FakeTensor:
        def __init__(self, dev):
            self.device = torch.device(dev)

    class _FakeModule(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def named_parameters(self, *args, **kwargs):
            yield "core._status_encoding.weight", _FakeTensor("cuda:0")

        def named_buffers(self, *args, **kwargs):
            return iter(())

    mod = _FakeModule()
    got = assert_on_device(mod, "cuda")
    assert got == torch.device("cuda:0")
    # Also accepts an already-normalised torch.device.
    assert assert_on_device(mod, torch.device("cuda:0")) == torch.device("cuda:0")
    with pytest.raises(RuntimeError, match="expected cpu"):
        assert_on_device(mod, "cpu")
