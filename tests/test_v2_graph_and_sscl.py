"""Unit tests for ROBUST v2 E-GraphSAGE, SSCL-IDS, and Constrained Problem-Space Evasion.

Runs strictly on CPU with tiny synthetic tensors (<1s execution time).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from robust.models.graph_and_sscl import (
    EGraphSAGEClassifier,
    SSCLBenignEncoder,
    apply_constrained_problem_space_evasion,
    build_host_graph_from_flows,
    info_nce_loss,
)


def test_e_graphsage_host_graph_forward_cpu() -> None:
    rng = np.random.default_rng(42)
    n_flows = 40
    n_features = 16
    src_hosts = np.array([f"10.0.0.{i % 8}:443" for i in range(n_flows)])
    dst_hosts = np.array([f"192.168.1.{i % 5}:80" for i in range(n_flows)])

    edge_index_np, num_nodes = build_host_graph_from_flows(src_hosts, dst_hosts)
    assert edge_index_np.shape == (2, n_flows)
    assert num_nodes <= 13

    edge_index = torch.tensor(edge_index_np, dtype=torch.long, device="cpu")
    edge_attr = torch.tensor(rng.standard_normal((n_flows, n_features)), dtype=torch.float32, device="cpu")

    model = EGraphSAGEClassifier(edge_in_dim=n_features, hidden_dim=32, num_classes=2).to("cpu")
    logits, edge_repr = model(edge_index, edge_attr, num_nodes)

    assert logits.shape == (n_flows, 2)
    assert edge_repr.shape == (n_flows, 32 * 3)
    assert torch.isfinite(logits).all()


def test_sscl_benign_encoder_and_infonce_cpu() -> None:
    torch.manual_seed(42)
    x = torch.randn(24, 16, device="cpu")
    encoder = SSCLBenignEncoder(in_dim=16, hidden_dim=32, proj_dim=16).to("cpu")

    z1 = encoder(x + 0.05 * torch.randn_like(x))
    z2 = encoder(x + 0.05 * torch.randn_like(x))
    emb = encoder.encode(x)

    # Verify L2 normalization on hypersphere
    norms = torch.linalg.norm(emb, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    loss = info_nce_loss(z1, z2, temperature=0.15)
    assert loss.ndim == 0
    assert float(loss.item()) > 0.0


def test_constrained_problem_space_evasion_monotonicity() -> None:
    df = pd.DataFrame(
        {
            "IN_BYTES": [400.0, 800.0, 1200.0, 500.0],
            "IN_PKTS": [4.0, 8.0, 10.0, 5.0],
            "OUT_BYTES": [200.0, 300.0, 100.0, 250.0],
            "OUT_PKTS": [2.0, 3.0, 1.0, 2.0],
            "FLOW_DURATION_MILLISECONDS": [100.0, 200.0, 50.0, 150.0],
            "SRC_TO_DST_SECOND_BYTES": [4000.0, 4000.0, 24000.0, 3333.3],
            "SRC_TO_DST_AVG_THROUGHPUT": [32000.0, 32000.0, 192000.0, 26666.4],
            "MAX_IP_PKT_LEN": [100.0, 100.0, 120.0, 100.0],
        }
    )
    feature_cols = list(df.columns)
    attack_mask = np.array([False, True, True, False])

    X_orig = df[feature_cols].to_numpy(dtype=np.float32)
    X_adv = apply_constrained_problem_space_evasion(
        df,
        feature_cols,
        attack_mask,
        delay_factor=3.0,
        pad_bytes_per_pkt=256.0,
        extra_fwd_pkts=4,
    )

    # Benign rows (0 and 3) must be completely untouched
    np.testing.assert_allclose(X_adv[0], X_orig[0])
    np.testing.assert_allclose(X_adv[3], X_orig[3])

    # Server response features (OUT_BYTES, OUT_PKTS) cannot be modified by attacker
    np.testing.assert_allclose(X_adv[:, 2], X_orig[:, 2])
    np.testing.assert_allclose(X_adv[:, 3], X_orig[:, 3])

    # Attack rows (1 and 2) must strictly increase duration, IN_PKTS, and IN_BYTES
    assert np.all(X_adv[1:3, 0] > X_orig[1:3, 0])  # IN_BYTES increased
    assert np.all(X_adv[1:3, 1] == X_orig[1:3, 1] + 4.0)  # IN_PKTS increased by 4
    assert np.all(X_adv[1:3, 4] >= X_orig[1:3, 4] * 3.0)  # Duration stretched by 3x
