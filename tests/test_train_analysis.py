import numpy as np
import pytest
import torch

from ic041.planner import PlannerCore
from ic041.train import TrainConfig, train, predict, build_model, count
from ic041 import analysis as A


def synth(n=192, seed=0, side_matters=True, core=None, d=256):
    """Synthetic cached features. With ``core`` given, the target is the core's own front-only trajectory plus a
    lateral offset that depends on the L/R token means (when side_matters), so only side content can reduce the loss."""
    rng = np.random.default_rng(seed)
    tok = rng.normal(size=(n, 3, 128, d)).astype(np.float16)
    status = np.zeros((n, 8), np.float32); status[np.arange(n), rng.integers(0, 3, n)] = 1; status[:, 4:] = rng.normal(size=(n, 4))
    w = np.random.default_rng(99).normal(size=d).astype(np.float32); w -= w.mean(); w /= np.linalg.norm(w)  # LayerNorm-visible direction
    side = (tok[:, 1].astype(np.float32).mean(1) @ w) - (tok[:, 2].astype(np.float32).mean(1) @ w)
    gt = np.zeros((n, 8, 3), np.float32)
    gt[:, :, 0] = np.linspace(1, 8, 8)[None] * 2
    if core is not None:
        with torch.no_grad():
            gt = core(torch.from_numpy(tok[:, 0]).float(), torch.from_numpy(status)).numpy().astype(np.float32).copy()
    if side_matters:
        gt[:, :, 1] += (np.linspace(0, 1, 8)[None] * side[:, None] * 60)
    return {"tokens": tok, "status": status, "gt": gt, "front_traj": np.zeros_like(gt), "ego_pose": np.zeros((n, 3)),
            "token": np.array([f"t{i}" for i in range(n)]), "log_name": np.array([f"l{i % 12}" for i in range(n)]),
            "map_location": np.array(["m"] * n)}


@pytest.mark.parametrize("arm", ["A0", "A1", "A1b", "A2", "A3", "A4", "A5"])
def test_every_arm_trains_one_epoch_and_a0_matches_core(arm):
    torch.manual_seed(0)
    core = PlannerCore().eval()
    tr, va = synth(96, 0), synth(48, 1)
    cfg = TrainConfig(arm=arm, seed=0, lr=1e-3, epochs=1, batch_size=32, lora_rank=2 if arm.startswith("A1") else None)
    adapter_params = 660_000
    r = train(core, tr, va, cfg, adapter_params=adapter_params)
    p = predict(r["model"], va, cfg)
    assert p.shape == (48, 8, 3) and np.isfinite(p).all()
    if arm == "A0":
        ref = core(torch.from_numpy(va["tokens"][:, 0]).float(), torch.from_numpy(va["status"])).detach().numpy()
        assert np.abs(p - ref).max() < 1e-5 and r["n_trainable"] == 0


def test_adapter_leaves_zero_gate_and_reduces_loss_on_a_learnable_residual():
    """Mechanics check: with a consistent residual target the gated adapter moves off the identity point and the
    validation loss falls below the released-planner (A0) loss. (The zero-gate saddle needs a gate learning-rate
    multiplier at this tiny scale; see TrainConfig.gate_lr_mult.)"""
    core = PlannerCore(d_model=64, d_ffn=128, num_layers=1, num_head=4).eval()  # small replica keeps the test fast
    tr, va = synth(256, 0, side_matters=False, core=core, d=64), synth(96, 1, side_matters=False, core=core, d=64)
    for d_ in (tr, va):
        d_["gt"] = d_["gt"].copy(); d_["gt"][:, :, 1] += 2.0
    res = {}
    for arm in ("A0", "A2"):
        cfg = TrainConfig(arm=arm, seed=0, lr=1e-2, epochs=30, batch_size=32, gate_lr_mult=10.0)
        r = train(core, tr, va, cfg)
        res[arm] = min(h["val_l1"] for h in r["history"])
        if arm == "A2":
            assert r["model"].adapter.gate.abs().max().item() > 0.05
    assert res["A2"] < res["A0"] * 0.8, res


def test_a2_starts_exactly_at_a0():
    core = PlannerCore().eval()
    va = synth(40, 1)
    cfg = TrainConfig(arm="A2", seed=0, epochs=1)
    model, _ = build_model(core, cfg)
    p = predict(model, va, cfg)
    ref = core(torch.from_numpy(va["tokens"][:, 0]).float(), torch.from_numpy(va["status"])).detach().numpy()
    assert np.abs(p - ref).max() < 1e-5


# ------------------------------------------------------------------ analysis
def make_scores(n=600, seed=0, gain_a2=1.0, a4_gain=0.0, a1_gain=0.0, noise=0.2, n_seeds=5):
    rng = np.random.default_rng(seed)
    labels = np.array(["TURN"] * 200 + ["LCM"] * 50 + ["OTHER"] * (n - 250))
    base = rng.uniform(70, 100, n)
    prim = labels != "OTHER"
    def arm(gain, seeds):
        return {s: base + gain * prim + rng.normal(0, noise, n) + rng.normal(0, 0.1) for s in range(seeds)}
    sc = {"A0": arm(0, 1), "A1": arm(a1_gain, 5), "A1b": arm(a1_gain - 0.1, 3), "A2": arm(gain_a2, 5),
          "A3": arm(gain_a2 - 0.1, 3), "A4": arm(a4_gain, 5), "A5": arm(gain_a2 + 0.8, 3)}
    return sc, labels


def test_decide_go():
    sc, lab = make_scores(gain_a2=2.0, a4_gain=0.2, a1_gain=0.2)
    d = A.decide(sc, lab, {"V0": True, "V1": True, "V2": True, "V3": True})
    assert d["verdict"] == "GO" and d["A1best"] == "A1"


def test_decide_kill_when_lora_matches():
    sc, lab = make_scores(gain_a2=1.0, a4_gain=0.0, a1_gain=1.0)
    assert A.decide(sc, lab)["verdict"] == "KILL"


def test_decide_inconclusive_when_shuffled_matches_or_regression():
    sc, lab = make_scores(gain_a2=2.0, a4_gain=1.95, a1_gain=0.0)
    d = A.decide(sc, lab)
    assert d["verdict"] == "INCONCLUSIVE" and not d["attribution_condition"] and not d["kill_condition"]
    sc, lab = make_scores(gain_a2=2.0, a4_gain=0.0, a1_gain=0.0)
    sc["A2"] = {s: v - 1.0 * (lab == "OTHER") * 5 for s, v in sc["A2"].items()}  # large drop outside the subset
    d = A.decide(sc, lab)
    assert not d["no_regression_condition"] and d["verdict"] == "INCONCLUSIVE"


def test_validity_failure_is_invalid_not_kill_and_none_blocks_go():
    sc, lab = make_scores(gain_a2=0.0, a4_gain=0.0, a1_gain=0.0)
    assert A.decide(sc, lab, {"V0": False})["verdict"] == "INVALID"
    sc, lab = make_scores(gain_a2=2.0, a4_gain=0.0, a1_gain=0.0)
    assert A.decide(sc, lab, {"V0": True, "V3": None})["verdict"] == "INCONCLUSIVE"


def test_sample_sd_uses_n_minus_1():
    m, s = A.mean_sd(np.array([1.0, 2.0, 3.0]))
    assert m == 2.0 and s == pytest.approx(1.0)


def test_bootstrap_and_strata():
    sc, lab = make_scores(gain_a2=2.0, a4_gain=0.0, a1_gain=0.0)
    bs = A.paired_bootstrap_G(sc, lab, n_boot=500, seed=1)
    assert bs["ci95"][0] < bs["G_point"] < bs["ci95"][1] and bs["G_point"] == pytest.approx(2.0, abs=0.2)
    dist = np.where(np.arange(len(lab)) % 2 == 0, 3.0, 25.0)
    r = A.stratified_report(sc, lab, dist)
    assert r["near"]["n"] > 0 and r["far"]["n"] > 0 and r["P6_far_ge_half_near"]
    pe = A.predicted_effects(sc, lab, dist)
    assert pe["P3_subset_A2_minus_A4_ge_0.5"] and pe["P4_subset_A5_minus_A2_ge_0.5"]


def test_nearest_train_distance():
    tr = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 50.0]]); tm = ["a", "a", "b"]
    te = np.array([[3.0, 4.0], [100.0, 12.0], [1.0, 1.0]]); tem = ["a", "a", "c"]
    d = A.nearest_train_distance(te, tem, tr, tm)
    assert d[0] == pytest.approx(5.0) and d[1] == pytest.approx(12.0) and np.isinf(d[2])



def test_select_lr_grids_gate_multiplier_for_a2_a3_a4_only(monkeypatch):
    """Frozen PREREG §2: g_lr ∈ {1, 10} is a multiplier on the base LR, on the gate of A2/A3/A4 only."""
    from dataclasses import asdict
    from ic041.train import GATE_LR_ARMS, GATE_LR_MULTS, TrainConfig, select_lr

    seen = []

    def fake_train(core, train_data, val_data, cfg, adapter_params=None):
        seen.append((cfg.arm, cfg.lr, cfg.gate_lr_mult))
        return {"history": [{"val_l1": float(cfg.lr) * 10.0 + float(cfg.gate_lr_mult)}],
                "model": None, "n_trainable": 0, "best_epoch": 1, "cfg": asdict(cfg)}

    monkeypatch.setattr("ic041.train.train", fake_train)
    lrs = (3e-4, 1e-3, 3e-3)
    for arm in GATE_LR_ARMS:
        seen.clear()
        r = select_lr(None, {}, {}, TrainConfig(arm=arm, seed=0, epochs=1), lrs=lrs)
        assert len(seen) == 6
        assert {(lr, g) for _arm, lr, g in seen} == {(lr, g) for lr in lrs for g in GATE_LR_MULTS}
        # val_l1 = 10*lr + g is smallest at lr=3e-4, g=1
        assert r["best_lr"] == 3e-4
        assert r["best_gate_lr_mult"] == 1.0
        assert len(r["val_l1_by_hparams"]) == 6

    for arm in ("A1", "A1b", "A5"):
        seen.clear()
        r = select_lr(None, {}, {}, TrainConfig(arm=arm, seed=0, epochs=1), lrs=lrs)
        assert len(seen) == 3
        assert all(g == 1.0 for _arm, lr, g in seen)
        assert r["best_gate_lr_mult"] == 1.0
        assert len(r["val_l1_by_hparams"]) == 3


def test_decide_without_a5_leaves_p4_unevaluated():
    sc, lab = make_scores(gain_a2=2.0, a4_gain=0.0, a1_gain=0.0)
    del sc["A5"]
    d = A.annotate_a5_status(A.decide(sc, lab, {"V0": True, "V2": True}), sc)
    assert d["verdict"] in ("KILL", "GO", "INCONCLUSIVE")
    assert d["A5_run"] is False and d["A5_status"] == "not_run"
    pe = A.predicted_effects(sc, lab)
    assert pe["P4_subset_A5_minus_A2_ge_0.5"] is None
    assert pe["P3_subset_A2_minus_A4_ge_0.5"] is True
