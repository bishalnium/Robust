"""CPU unit tests for ROBUST v3 5-branch multi-modal architecture & label-free graph construction."""

from __future__ import annotations

import inspect
import numpy as np
import torch

from robust.models.robust_v3_multimodal import (
    BiGRUTemporalFlowEncoder,
    FTTransformerFlowClassifier,
    GatedMoEMetaRouter,
    GATv2EdgeGraphSAGEClassifier,
    MaskedContrastiveAutoencoder,
    build_label_free_host_graph,
)


def test_label_free_host_graph_zero_leakage():
    sig = inspect.signature(build_label_free_host_graph)
    param_names = list(sig.parameters.keys())
    assert "y" not in param_names and "y_bin" not in param_names and "y_multi" not in param_names

    rng = np.random.default_rng(42)
    X = rng.standard_normal((40, 77)).astype(np.float32)
    ei1, n_nodes1 = build_label_free_host_graph(X, window_stride=20)
    ei2, n_nodes2 = build_label_free_host_graph(X, window_stride=20)
    assert ei1.shape == (2, 40)
    assert n_nodes1 == n_nodes2
    assert np.array_equal(ei1, ei2)


def test_ft_transformer_forward():
    model = FTTransformerFlowClassifier(
        num_features=77,
        d_token=32,
        n_heads=4,
        n_layers=2,
        num_classes=15,
    )
    x = torch.randn(16, 77)
    logits, cls_emb = model(x)
    assert logits.shape == (16, 15)
    assert cls_emb.shape == (16, 64)


def test_gatv2_egraphsage_forward():
    x_flows = torch.randn(24, 77)
    ei_np, n_nodes = build_label_free_host_graph(x_flows.numpy(), window_stride=12)
    edge_index = torch.tensor(ei_np, dtype=torch.long)
    model = GATv2EdgeGraphSAGEClassifier(
        edge_in_dim=77,
        hidden_dim=32,
        n_heads=4,
        num_classes=15,
    )
    logits, edge_repr = model(edge_index, x_flows, num_nodes=n_nodes)
    assert logits.shape == (24, 15)
    assert edge_repr.shape == (24, 96)


def test_bigru_temporal_and_mae_sscl_and_moe():
    x_flows = torch.randn(20, 77)

    gru = BiGRUTemporalFlowEncoder(in_dim=77, hidden_dim=32, window_size=8, num_classes=15)
    gru_logits, gru_emb = gru(x_flows)
    assert gru_logits.shape == (20, 15)
    assert gru_emb.shape == (20, 32)

    mae = MaskedContrastiveAutoencoder(in_dim=77, hidden_dim=32, proj_dim=16)
    x_rec, z, h = mae(x_flows)
    assert x_rec.shape == (20, 77)
    assert z.shape == (20, 16)
    assert h.shape == (20, 32)
    err = mae.anomaly_score(x_flows)
    assert err.shape == (20,)

    moe = GatedMoEMetaRouter(in_dim=77, num_experts=4, num_classes=15)
    expert_probs = [torch.softmax(torch.randn(20, 15), dim=-1) for _ in range(4)]
    fused_prob, weights = moe(x_flows, expert_probs)
    assert fused_prob.shape == (20, 15)
    assert weights.shape == (20, 4)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(20), atol=1e-5)


def test_exported_v3_cpu_inference_engine():
    from robust.models.v3_inference import RobustV3CPUInferenceEngine

    engine = RobustV3CPUInferenceEngine("models/v3_final")
    assert engine.num_features == 77
    assert engine.num_classes == 15
    assert "detailed_v3_summary_metrics" in engine.model_card

    rng = np.random.default_rng(123)
    X_sample = rng.uniform(0.0, 500.0, size=(32, 77)).astype(np.float32)
    out = engine.predict_batch(X_sample, budget_pct=5.0)
    assert out["pred_bin"].shape == (32,)
    assert out["pred_multi"].shape == (32,)
    assert len(out["pred_class_names"]) == 32
    assert out["multi_class_probs"].shape == (32, 15)
    assert out["moe_gate_weights"].shape == (32, 4)
    assert len(out["triage_actions"]) == 32

