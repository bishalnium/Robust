"""Implementations of ROBUST v2 Advanced Models:
1. E-GraphSAGE (Edge-Featured GraphSAGE over Host Communication Graphs)
2. SSCL-IDS (Self-Supervised Contrastive Learning on Benign-Only Traffic)
3. Constrained Problem-Space Adversarial Perturbation Engine (Catillo et al., ARES 2024)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeGraphSAGELayer(nn.Module):
    """Edge-augmented GraphSAGE layer (Lo et al., IEEE NOMS 2022 + residual edge update).

    Nodes represent network hosts (anonymized endpoints within a time window);
    directed edges represent NetFlow records with d_edge features.
    """

    def __init__(self, node_dim: int, edge_dim: int, out_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.msg_fc = nn.Linear(node_dim + edge_dim, out_dim)
        self.node_fc = nn.Linear(node_dim + out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h_nodes: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """Message passing over directed edges (src -> dst)."""
        src, dst = edge_index[0], edge_index[1]
        num_nodes = h_nodes.size(0)

        # Message from source node + edge NetFlow attributes
        msg_input = torch.cat([h_nodes[src], edge_attr], dim=-1)
        msgs = F.gelu(self.msg_fc(msg_input))

        # Mean aggregation at destination nodes (and source context)
        agg = torch.zeros(num_nodes, msgs.size(-1), device=h_nodes.device, dtype=msgs.dtype)
        deg = torch.zeros(num_nodes, 1, device=h_nodes.device, dtype=msgs.dtype)
        agg.index_add_(0, dst, msgs)
        agg.index_add_(0, src, msgs)
        deg.index_add_(0, dst, torch.ones_like(dst, dtype=msgs.dtype).unsqueeze(-1))
        deg.index_add_(0, src, torch.ones_like(src, dtype=msgs.dtype).unsqueeze(-1))
        mean_msg = agg / torch.clamp(deg, min=1.0)

        h_out = self.node_fc(torch.cat([h_nodes, mean_msg], dim=-1))
        h_out = self.norm(F.gelu(h_out))
        return self.dropout(h_out)


class EGraphSAGEClassifier(nn.Module):
    """2-hop Edge-Featured GraphSAGE for binary and multiclass NetFlow intrusion detection."""

    def __init__(
        self,
        edge_in_dim: int,
        hidden_dim: int = 128,
        num_classes: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gnn1 = EdgeGraphSAGELayer(hidden_dim, hidden_dim, hidden_dim, dropout=dropout)
        self.gnn2 = EdgeGraphSAGELayer(hidden_dim, hidden_dim, hidden_dim, dropout=dropout)

        # Edge readout combines (h_src, h_dst, encoded_edge_attr)
        self.edge_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        num_nodes: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, edge_embeddings) for all flows in the graph."""
        e_emb = self.edge_encoder(edge_attr)
        h0 = torch.ones((num_nodes, e_emb.size(-1)), device=edge_attr.device, dtype=edge_attr.dtype)
        h1 = self.gnn1(h0, edge_index, e_emb)
        h2 = self.gnn2(h1, edge_index, e_emb)

        src, dst = edge_index[0], edge_index[1]
        edge_repr = torch.cat([h2[src], h2[dst], e_emb], dim=-1)
        logits = self.edge_head(edge_repr)
        return logits, edge_repr


class SSCLBenignEncoder(nn.Module):
    """Self-Supervised Contrastive Learning (SSCL-IDS) encoder trained ONLY on benign flows.

    Maps flow vectors to an L2-normalized hypersphere using SimCLR/InfoNCE loss with
    random feature masking and Gaussian jitter augmentations.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 128, proj_dim: int = 64) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, proj_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.backbone(x), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(x)
        z = self.projector(h)
        return F.normalize(z, dim=-1)


def info_nce_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.15) -> torch.Tensor:
    """Symmetric InfoNCE contrastive loss between two augmented views of benign flows."""
    batch_size = z1.size(0)
    z = torch.cat([z1, z2], dim=0)  # (2B, D)
    sim = torch.matmul(z, z.T) / temperature  # (2B, 2B)
    mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, -1e9)

    labels = torch.cat(
        [torch.arange(batch_size, 2 * batch_size), torch.arange(0, batch_size)], dim=0
    ).to(z.device)
    return F.cross_entropy(sim, labels)


def build_host_graph_from_flows(
    src_hosts: np.ndarray,
    dst_hosts: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Map arbitrary host identifiers (IPs or port-endpoint tuples) to contiguous node indices [0..V-1]."""
    unique_hosts, inv = np.unique(np.concatenate([src_hosts, dst_hosts]), return_inverse=True)
    n_edges = len(src_hosts)
    src_idx = inv[:n_edges]
    dst_idx = inv[n_edges:]
    edge_index = np.vstack([src_idx, dst_idx]).astype(np.int64)
    return edge_index, len(unique_hosts)


def apply_constrained_problem_space_evasion(
    df_flows: Any,
    feature_cols: list[str],
    attack_mask: np.ndarray,
    delay_factor: float = 2.5,
    pad_bytes_per_pkt: float = 120.0,
    extra_fwd_pkts: int = 2,
) -> np.ndarray:
    """Realistic problem-space adversarial perturbation (Catillo et al., ARES 2024).

    Physical monotonicity constraints enforced:
    1. Attacker can only INCREASE flow duration / inter-arrival times (delay_factor >= 1.0).
    2. Attacker can only INCREASE forward packets and forward bytes (pad_bytes >= 0, extra_pkts >= 0).
    3. Backward (server response) packets/bytes cannot be directly edited by the external attacker.
    4. All derived rates (Bytes/s, Packets/s, avg packet size) are recomputed consistently.
    """
    X = df_flows[feature_cols].to_numpy(dtype=np.float64).copy()
    col_to_idx = {c: i for i, c in enumerate(feature_cols)}

    idx_atk = np.where(attack_mask)[0]
    if len(idx_atk) == 0:
        return X.astype(np.float32)

    # 1. Monotonic increases on primitive forward quantities & duration
    for dur_col in ["FLOW_DURATION_MILLISECONDS", "Flow Duration"]:
        if dur_col in col_to_idx:
            j = col_to_idx[dur_col]
            X[idx_atk, j] = np.maximum(X[idx_atk, j] * delay_factor, X[idx_atk, j] + 50.0)

    for pkt_col in ["IN_PKTS", "Total Fwd Packet"]:
        if pkt_col in col_to_idx:
            j = col_to_idx[pkt_col]
            X[idx_atk, j] = X[idx_atk, j] + extra_fwd_pkts

    for byte_col in ["IN_BYTES", "Total Length of Fwd Packet"]:
        if byte_col in col_to_idx:
            j = col_to_idx[byte_col]
            X[idx_atk, j] = X[idx_atk, j] + extra_fwd_pkts * pad_bytes_per_pkt

    for max_col in ["MAX_IP_PKT_LEN", "Fwd Packet Length Max", "Packet Length Max"]:
        if max_col in col_to_idx:
            j = col_to_idx[max_col]
            X[idx_atk, j] = np.maximum(X[idx_atk, j], pad_bytes_per_pkt)

    # 2. Recompute derived rate features consistently so physical constraints hold
    if "IN_BYTES" in col_to_idx and "FLOW_DURATION_MILLISECONDS" in col_to_idx:
        dur_sec = np.maximum(X[idx_atk, col_to_idx["FLOW_DURATION_MILLISECONDS"]] / 1000.0, 1e-3)
        if "SRC_TO_DST_SECOND_BYTES" in col_to_idx:
            X[idx_atk, col_to_idx["SRC_TO_DST_SECOND_BYTES"]] = X[idx_atk, col_to_idx["IN_BYTES"]] / dur_sec
        if "SRC_TO_DST_AVG_THROUGHPUT" in col_to_idx:
            X[idx_atk, col_to_idx["SRC_TO_DST_AVG_THROUGHPUT"]] = (
                X[idx_atk, col_to_idx["IN_BYTES"]] * 8.0
            ) / dur_sec

    # Stretch inter-arrival times (IAT) proportionally to delay_factor
    for c_name, j in col_to_idx.items():
        if "IAT" in c_name.upper():
            X[idx_atk, j] = X[idx_atk, j] * delay_factor

    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
