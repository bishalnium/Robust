"""Unit & integrity tests for ROBUST v4 2025-2026 SOTA models and ACI-DECT v4 triage."""

from __future__ import annotations

import numpy as np
import torch

from robust.models.robust_v4_sota import (
    BiMambaFlowEncoder,
    FullEpochMAESVDD,
    ModernNCAClassifier,
    TabMPLEClassifier,
    UncertaintyGatedMetaRouter,
    compute_quantile_bins,
)
from robust.triage.aci_dect_v4 import (
    ACIDECTv4Engine,
    conformal_p_value,
    hierarchical_2pillar_dect_v4,
    jensen_shannon_divergence,
    vovk_wang_harmonic_merge,
)


def test_tabm_ple_and_epistemic_uncertainty_shapes() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(48, 24)).astype(np.float32)
    bins = compute_quantile_bins(X, n_bins=8)
    assert bins.shape == (24, 9)
    assert np.all(np.diff(bins, axis=1) > 0.0)

    model = TabMPLEClassifier(bins, num_classes=6, k=16, d_embed=4, hidden_dim=64, n_blocks=2)
    out = model.predict_with_uncertainty(torch.tensor(X))
    assert out["probs_multi"].shape == (48, 6)
    assert out["probs_bin"].shape == (48,)
    assert out["epistemic_mi"].shape == (48,)
    assert out["epistemic_std"].shape == (48,)
    assert torch.allclose(out["probs_multi"].sum(dim=-1), torch.ones(48), atol=1e-4)
    assert torch.all(out["epistemic_mi"] >= 0.0)


def test_bimamba_flow_chronological_windows() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(64, 20)).astype(np.float32)
    bins = compute_quantile_bins(X, n_bins=8)
    model = BiMambaFlowEncoder(bins, num_classes=5, d_model=48, d_state=8, n_layers=1, d_embed=4)
    lm, lb, hw = model.forward_windows(torch.tensor(X).view(2, 32, 20))
    assert lm.shape == (2, 32, 5)
    assert lb.shape == (2, 32, 2)
    assert hw.shape == (2, 32, 48)


def test_modern_nca_and_mae_svdd_and_meta_router() -> None:
    rng = np.random.default_rng(9)
    X = rng.normal(size=(32, 16)).astype(np.float32)
    y = rng.integers(0, 5, size=32)
    bins = compute_quantile_bins(X, n_bins=8)
    xt = torch.tensor(X)
    yt = torch.tensor(y, dtype=torch.long)

    nca = ModernNCAClassifier(bins, num_classes=5, d_embed=4, d_metric=32, hidden_dim=64)
    z_sup = nca.encode(xt)
    p_nca, aux, z_q = nca.forward_nca(xt, z_sup, yt, exclude_self=True)
    assert p_nca.shape == (32, 5)
    assert aux.shape == (32, 5)
    assert z_q.shape == (32, 32)
    assert torch.allclose(p_nca.sum(dim=-1), torch.ones(32), atol=1e-4)

    mae = FullEpochMAESVDD(in_dim=16, hidden_dim=48, latent_dim=24)
    rec, svdd, h = mae.anomaly_components(xt)
    assert rec.shape == (32,) and svdd.shape == (32,) and h.shape == (32, 24)
    assert torch.all(rec >= 0.0) and torch.all(svdd >= 0.0)

    router = UncertaintyGatedMetaRouter(num_experts=4, num_classes=5, extra_uncert_dim=4)
    logits, w = router([p_nca] * 4, torch.randn(32, 4))
    assert logits.shape == (32, 5) and w.shape == (32, 4)
    assert torch.allclose(w.sum(dim=-1), torch.ones(32), atol=1e-4)


def test_aci_dect_v4_finite_sample_validity_and_monotonic_p_values() -> None:
    rng = np.random.default_rng(123)
    cal = rng.normal(loc=0.0, scale=1.0, size=2000)
    # Larger nonconformity score must produce smaller (or equal) conformal p-value
    p_low = conformal_p_value(cal, np.array([-1.0]))[0]
    p_high = conformal_p_value(cal, np.array([3.5]))[0]
    assert 0.0 < p_high < p_low <= 1.0

    # Vovk-Wang merge stays bounded in (0, 1]
    p_mat = np.array([[0.001, 0.9, 0.8, 0.7, 0.6], [0.9, 0.9, 0.9, 0.9, 0.9]])
    merged = vovk_wang_harmonic_merge(p_mat)
    assert merged[0] < 0.01 and merged[1] > 0.8

    # End-to-end ACIDECTv4Engine catches high-novelty silent FNs
    n_cal, n_te = 400, 300
    yh_c = np.zeros(n_cal, dtype=int)
    yh_c[200:] = 1
    dect = ACIDECTv4Engine().fit_calibration(
        yh_c,
        rng.uniform(0, 0.1, n_cal),
        rng.uniform(0, 1.0, n_cal),
        rng.uniform(0, 0.1, n_cal),
        rng.uniform(0, 1.0, n_cal),
        rng.uniform(0, 1.0, n_cal),
    )
    yh_t = np.zeros(n_te, dtype=int)
    is_err = np.zeros(n_te, dtype=bool)
    s_nov_t = rng.uniform(0, 1.0, n_te)
    # Inject 30 silent confident FNs (low s_clf, HIGH novelty s_nov_t!)
    is_err[:30] = True
    s_nov_t[:30] = rng.uniform(4.0, 6.0, 30)

    out = dect.score_p_values(
        yh_t,
        rng.uniform(0, 0.05, n_te),
        s_nov_t,
        rng.uniform(0, 0.1, n_te),
        rng.uniform(0, 1.0, n_te),
        rng.uniform(0, 1.0, n_te),
    )
    top30 = np.argsort(out["p_fused"])[:30]
    assert np.mean(is_err[top30]) >= 0.90

    aci = dect.evaluate_online_aci_stream(out["p_fused"], is_err, alpha_target=0.05, gamma=0.02, batch_size=50)
    assert aci["empirical_coverage"] >= 0.95
    assert aci["aci_error_recall"] >= 0.80

    # JS divergence sanity
    p1 = np.array([[0.9, 0.1], [0.5, 0.5]])
    p2 = np.array([[0.1, 0.9], [0.5, 0.5]])
    js = jensen_shannon_divergence([p1, p2])
    assert js[0] > 0.2 and js[1] < 1e-6

    # Hierarchical 2-Pillar K=2 Vovk-Wang DECT v4 beats classifier-only D5 on silent OOD misses
    pc, po, pf = hierarchical_2pillar_dect_v4(
        yh_c,
        rng.uniform(0, 0.1, n_cal),
        [rng.uniform(0, 1.0, n_cal), rng.uniform(0, 1.0, n_cal)],
        yh_t,
        rng.uniform(0, 0.05, n_te),
        [s_nov_t, s_nov_t],
    )
    assert np.mean(is_err[np.argsort(pf)[:30]]) > np.mean(is_err[np.argsort(pc)[:30]])


def test_v4_exported_l4_checkpoints_and_api_endpoints() -> None:
    from pathlib import Path
    from fastapi.testclient import TestClient
    from api.main import app

    assert Path("models/v4_final/model_card_v4.json").exists()
    client = TestClient(app)

    r_card = client.get("/api/v1/model/v4/card")
    assert r_card.status_code == 200
    card = r_card.json()
    assert card["version"] == "4.0.0-l4-sota"
    assert card["detailed_v4_summary"]["acc_15class"] >= 0.96
    assert card["detailed_v4_summary"]["macro_f1_15class"] >= 0.92

    r_pred = client.post(
        "/api/v1/model/v4/predict",
        json={
            "features": {
                "Protocol": 6.0,
                "Flow Duration": 120000.0,
                "Total Fwd Packet": 18.0,
                "Total Length of Fwd Packet": 2400.0,
                "Flow Bytes/s": 25000.0,
            },
            "budget_pct": 5.0,
        },
    )
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["model_version"] == "4.0.0-l4-sota"
    assert body["action"] in ("AUTO_BENIGN", "AUTO_ATTACK", "DEFER_ANALYST")
    assert 0.0 <= body["p_fused"] <= 1.0
    assert abs(sum(body["router_weights"].values()) - 1.0) < 0.01
