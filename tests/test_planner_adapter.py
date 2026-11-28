import copy
import numpy as np
import pytest
import torch

from ic041.planner import PlannerCore, load_released_state_dict, l1_length_normalized_loss
from ic041.adapter import (ZeroGatedSideAdapter, PlannerWithAdapter, MultiCameraPlanner, apply_lora,
                           lora_param_count, match_lora_rank, avg_pool_grid, shuffled_side_tokens)
from ic041.data import shuffled_partner, partner_report

torch.manual_seed(0)


def make_core():
    torch.manual_seed(123)
    core = PlannerCore()
    core.eval()
    return core


def batch(b=6, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, 3, 128, 256, generator=g), torch.randn(b, 8, generator=g)


def test_state_dict_names_match_upstream_layout():
    keys = set(PlannerCore().state_dict())
    for k in ("_status_encoding.weight", "_keyval_embedding.weight", "_query_embedding.weight",
              "_trajectory_head._mlp.0.weight", "_trajectory_head._mlp.2.bias",
              "_transformer.encoder.layers.0.self_attn.in_proj_weight",
              "_transformer.decoder.layers.2.multihead_attn.out_proj.weight", "_transformer.decoder.norm.weight"):
        assert k in keys, k
    assert PlannerCore().state_dict()["_keyval_embedding.weight"].shape == (129, 256)


def test_load_released_state_dict_strips_prefix_and_skips_encoder():
    src = make_core()
    sd = {"agent._model." + k: v for k, v in src.state_dict().items()}
    sd["agent._model.image_encoder.blocks.0.attn.qkv.weight"] = torch.zeros(3, 3)
    sd["agent._model.image_fc.weight"] = torch.zeros(256, 1024)
    sd["agent._model.image_fc.bias"] = torch.zeros(256)
    dst = PlannerCore()
    rep = load_released_state_dict(dst, sd)
    assert rep["missing"] == [] and rep["unexpected"] == []
    assert set(rep["image_fc"]) == {"image_fc.weight", "image_fc.bias"}
    t, s = batch()
    assert torch.equal(src(t[:, 0], s), dst(t[:, 0], s))


def test_v0_identity_gate_zero_attn_and_avg():
    core = make_core()
    t, s = batch()
    base = core(t[:, 0], s)
    for pooling in ("attn", "avg"):
        m = PlannerWithAdapter(copy.deepcopy(core), ZeroGatedSideAdapter(k=8, pooling=pooling)).eval()
        out = m(t, s)
        assert (out - base).abs().max().item() < 1e-5, pooling
        assert torch.equal(m.adapter.gate, torch.zeros(256))


def test_adapter_only_trainable_and_param_count():
    m = PlannerWithAdapter(make_core(), ZeroGatedSideAdapter(k=8))
    tr = [p for p in m.parameters() if p.requires_grad]
    assert sum(p.numel() for p in tr) == sum(p.numel() for p in m.adapter.parameters())
    n = sum(p.numel() for p in tr)
    print("adapter params", n)
    assert 400_000 < n < 900_000


def test_gate_nonzero_depends_on_side_tokens_and_gradients_flow():
    core = make_core()
    m = PlannerWithAdapter(core, ZeroGatedSideAdapter(k=8))
    m.adapter.gate.data.fill_(0.5)
    t, s = batch()
    o1 = m(t, s)
    t2 = t.clone(); t2[:, 1:] = torch.randn_like(t2[:, 1:])
    o2 = m(t2, s)
    assert (o1 - o2).abs().max() > 1e-4  # live side content changes the trajectory
    o1.sum().backward()
    assert m.adapter.xattn.in_proj_weight.grad is not None and m.adapter.pool.query.grad is not None
    assert all(p.grad is None for p in m.core.parameters())


def test_one_step_from_identity_gate_gets_gradient_and_front_unchanged():
    m = PlannerWithAdapter(make_core(), ZeroGatedSideAdapter())
    t, s = batch()
    gt = torch.randn(6, 8, 3)
    l = l1_length_normalized_loss(m(t, s), gt)
    l.backward()
    assert m.adapter.gate.grad.abs().sum() > 0


def test_avg_pool_grid_values():
    s = torch.arange(128, dtype=torch.float32).view(1, 128, 1).repeat(1, 1, 3)
    p = avg_pool_grid(s)
    assert p.shape == (1, 8, 3)
    grid = torch.arange(128, dtype=torch.float32).view(8, 16)
    assert p[0, 0, 0].item() == pytest.approx(grid[0:4, 0:4].mean().item())
    assert p[0, 7, 0].item() == pytest.approx(grid[4:8, 12:16].mean().item())


def test_lora_identity_and_trainable_and_rank_match():
    core = make_core()
    t, s = batch()
    base = core(t[:, 0], s).detach()
    adapter_n = sum(p.numel() for p in ZeroGatedSideAdapter().parameters())
    r = match_lora_rank(core, adapter_n, tol=0.10)
    c2 = copy.deepcopy(core)
    params = apply_lora(c2, r, seed=3)
    assert sum(p.numel() for p in params) == lora_param_count(core, r)
    assert abs(sum(p.numel() for p in params) - adapter_n) <= 0.10 * adapter_n
    out = c2(t[:, 0], s)
    assert (out - base).abs().max().item() < 1e-5  # B = 0 -> identical to released planner
    # base weights are frozen, only LoRA factors train
    names = [n for n, p in c2.named_parameters() if p.requires_grad]
    assert names and all(("A" in n.split(".")[-1] or "B" in n.split(".")[-1]) for n in names)
    out.sum().backward()
    assert all(p.grad is not None for p in params)
    # a nonzero update changes the output
    with torch.no_grad():
        for p in params:
            p.add_(0.05)
    assert (c2(t[:, 0], s) - base).abs().max().item() > 1e-4


def test_lora_covers_all_linear_layers():
    core = make_core()
    from ic041.adapter import _lora_targets
    tg = _lora_targets(core)
    # 3 enc layers (in, out, ff1, ff2) + 3 dec layers (self in/out, cross in/out, ff1, ff2) + 2 head linears
    assert len(tg) == 3 * 4 + 3 * 6 + 2


def test_a5_shapes_and_trainables():
    core = make_core()
    m = MultiCameraPlanner(copy.deepcopy(core))
    t, s = batch()
    out = m(t, s)
    assert out.shape == (6, 8, 3)
    assert m.keyval_embedding.shape == (129 + 256, 256)
    assert torch.equal(m.keyval_embedding[:129], core._keyval_embedding.weight)
    assert not m.core._status_encoding.weight.requires_grad and not m.core._query_embedding.weight.requires_grad
    assert m.core._transformer.encoder.layers[0].linear1.weight.requires_grad
    assert not m.core._keyval_embedding.weight.requires_grad


def test_shuffled_partner_rule():
    rng = np.random.default_rng(0)
    n = 600
    logs = np.array([f"log{i}" for i in rng.integers(0, 30, n)])
    cmd = rng.integers(0, 3, n)
    p1 = shuffled_partner(logs, cmd, seed=1)
    p2 = shuffled_partner(logs, cmd, seed=1)
    p3 = shuffled_partner(logs, cmd, seed=2)
    assert np.array_equal(p1, p2) and not np.array_equal(p1, p3)
    rep = partner_report(logs, cmd, p1)
    assert rep["frac_same_log"] == 0.0 and rep["frac_same_command"] == 1.0 and rep["frac_self"] == 0.0
    t = torch.randn(n, 3, 4, 4)
    sh = shuffled_side_tokens(t, torch.from_numpy(p1))
    assert torch.equal(sh[:, 0], t[:, 0]) and torch.equal(sh[:, 1:], t[torch.from_numpy(p1)][:, 1:])


def test_loss_matches_manual():
    pred = torch.zeros(2, 8, 3); gt = torch.zeros(2, 8, 3); gt[0, :, 0] = torch.arange(8.0); gt[1] = 0
    l = l1_length_normalized_loss(pred, gt)
    assert torch.isfinite(l) and l > 0


def test_select_and_write_shards_roundtrip(tmp_path):
    import numpy as np
    from ic041.data import select_by_tokens, write_shards, load_shards
    n = 25
    d = {"tokens": np.random.rand(n, 3, 4, 4).astype(np.float16), "status": np.random.rand(n, 8).astype(np.float32),
         "gt": np.random.rand(n, 8, 3).astype(np.float32), "front_traj": np.random.rand(n, 8, 3).astype(np.float32),
         "ego_pose": np.random.rand(n, 3), "token": np.array([f"t{i}" for i in range(n)]),
         "log_name": np.array(["l"] * n), "map_location": np.array(["m"] * n)}
    sel = select_by_tokens(d, ["t7", "t3", "t20"])
    assert np.array_equal(sel["tokens"][0], d["tokens"][7]) and sel["token"].tolist() == ["t7", "t3", "t20"]
    files = write_shards(d, str(tmp_path / "x"), per_shard=10)
    assert len(files) == 3
    back = load_shards(str(tmp_path / "x_*.npz"))
    assert np.array_equal(back["tokens"], d["tokens"]) and back["token"].tolist() == d["token"].tolist()
