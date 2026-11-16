"""ROBUST v3 — Deep 5-Branch Multi-Modal Intrusion Detection & 5-Evidence Conformal Triage Architecture.

Combines five complementary model families to handle multi-network heterogeneity, 15-class fine-grained
attacks, and physically coupled bidirectional red-team evasion:
1. Hardened Multi-Domain GBDT Expert (XGBoost + LightGBM)
2. FTTransformerFlowClassifier: Feature-Tokenized Multi-Head Self-Attention Transformer with Residual Tabular Skip
3. GATv2EdgeGraphSAGEClassifier: Label-Free Multi-Head Dynamic Edge-Attention Graph Neural Network
4. BiGRUTemporalFlowEncoder: Bidirectional GRU over sequential sliding flow windows with Residual Skip
5. MaskedContrastiveAutoencoder (MAE-SSCL): Joint 30%-Masked Feature Reconstruction + InfoNCE Contrastive Hypersphere
6. GatedMoEMetaRouter: Learnable Mixture-of-Experts router fusing all branches with calibrated thresholds.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_label_free_host_graph(X_raw_or_scaled: np.ndarray, window_stride: int = 250) -> tuple[np.ndarray, int]:
    """Constructs a host-communication graph 100% from observable flow features (ZERO label access).

    - Destination service endpoint node (`dst`): derived from temporal window + Protocol (col 0) +
      quantized server TCP initial window (col 66) + minimum segment header bucket (col 68).
    - Source actor/host node (`src`): derived from temporal window + quantized client TCP initial
      window (col 65) + forward packet length profile bucket (col 6) + pacing cadence bucket (col 16).
    """
    n, num_cols = X_raw_or_scaled.shape
    win = np.arange(n) // max(1, window_stride)

    proto = np.round(np.abs(X_raw_or_scaled[:, 0]) * 10).astype(np.int64) % 17
    bwd_win = np.round(np.abs(X_raw_or_scaled[:, min(66, num_cols - 1)]) * 5).astype(np.int64) % 24
    seg_min = np.round(np.abs(X_raw_or_scaled[:, min(68, num_cols - 1)]) * 4).astype(np.int64) % 8

    fwd_win = np.round(np.abs(X_raw_or_scaled[:, min(65, num_cols - 1)]) * 6).astype(np.int64) % 32
    fwd_max = np.round(np.abs(X_raw_or_scaled[:, min(6, num_cols - 1)]) * 4).astype(np.int64) % 16
    iat_bkt = np.round(np.abs(X_raw_or_scaled[:, min(16, num_cols - 1)]) * 4).astype(np.int64) % 12

    # Hash into disjoint integer node IDs for dst and src within each temporal window
    dst_keys = win * 100_000 + proto * 1_000 + bwd_win * 20 + seg_min
    src_keys = 1_000_000_000 + win * 100_000 + fwd_win * 1_000 + fwd_max * 30 + iat_bkt

    all_keys = np.concatenate([src_keys, dst_keys])
    uniq, inv = np.unique(all_keys, return_inverse=True)
    edge_index = np.vstack([inv[:n], inv[n:]]).astype(np.int64)
    return edge_index, int(len(uniq))


class FTTransformerFlowClassifier(nn.Module):
    """Feature Tokenizer + Multi-Head Self-Attention Transformer with Residual Tabular Highway."""

    def __init__(
        self,
        num_features: int,
        d_token: int = 40,
        n_heads: int = 4,
        n_layers: int = 2,
        num_classes: int = 15,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.d_token = d_token

        self.feature_weights = nn.Parameter(torch.randn(1, num_features, d_token) * 0.02)
        self.feature_biases = nn.Parameter(torch.zeros(1, num_features, d_token))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_token)

        # Residual Tabular MLP skip branch preserves sharp threshold boundaries alongside attention
        self.tab_skip = nn.Sequential(
            nn.Linear(num_features, d_token * 2),
            nn.LayerNorm(d_token * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_token * 2, d_token),
            nn.LayerNorm(d_token),
            nn.GELU(),
        )
        self.head_multi = nn.Linear(d_token * 2, num_classes)
        self.head_bin = nn.Linear(d_token * 2, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = x.size(0)
        tokens = x.unsqueeze(-1) * self.feature_weights + self.feature_biases
        cls = self.cls_token.expand(bsz, -1, -1)
        seq = torch.cat([cls, tokens], dim=1)
        out = self.transformer(seq)
        cls_emb = self.norm(out[:, 0, :])
        skip_emb = self.tab_skip(x)
        fused = torch.cat([cls_emb, skip_emb], dim=-1)
        return self.head_multi(fused), fused

    def forward_both(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = x.size(0)
        tokens = x.unsqueeze(-1) * self.feature_weights + self.feature_biases
        cls = self.cls_token.expand(bsz, -1, -1)
        seq = torch.cat([cls, tokens], dim=1)
        out = self.transformer(seq)
        cls_emb = self.norm(out[:, 0, :])
        skip_emb = self.tab_skip(x)
        fused = torch.cat([cls_emb, skip_emb], dim=-1)
        return self.head_multi(fused), self.head_bin(fused), fused


class GATv2EdgeLayer(nn.Module):
    """Dynamic Multi-Head Graph Attention (GATv2) conditioned on directed NetFlow edge attributes."""

    def __init__(self, node_dim: int, edge_dim: int, out_dim: int, n_heads: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        assert out_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = out_dim // n_heads

        self.lin_src = nn.Linear(node_dim, out_dim, bias=False)
        self.lin_dst = nn.Linear(node_dim, out_dim, bias=False)
        self.lin_edge = nn.Linear(edge_dim, out_dim, bias=False)
        self.attn_vec = nn.Parameter(torch.randn(1, n_heads, self.head_dim) * 0.05)

        self.msg_proj = nn.Linear(node_dim + edge_dim, out_dim)
        self.out_proj = nn.Linear(node_dim + out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h_nodes: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        num_nodes = h_nodes.size(0)
        num_edges = src.size(0)

        q_src = self.lin_src(h_nodes[src]).view(num_edges, self.n_heads, self.head_dim)
        k_dst = self.lin_dst(h_nodes[dst]).view(num_edges, self.n_heads, self.head_dim)
        e_proj = self.lin_edge(edge_attr).view(num_edges, self.n_heads, self.head_dim)

        raw_score = (F.leaky_relu(q_src + k_dst + e_proj, 0.2) * self.attn_vec).sum(dim=-1)
        gate = torch.sigmoid(raw_score).mean(dim=-1, keepdim=True)

        msgs = F.gelu(self.msg_proj(torch.cat([h_nodes[src], edge_attr], dim=-1))) * gate
        agg = torch.zeros(num_nodes, msgs.size(-1), device=h_nodes.device, dtype=msgs.dtype)
        deg = torch.zeros(num_nodes, 1, device=h_nodes.device, dtype=msgs.dtype)

        agg.index_add_(0, dst, msgs)
        agg.index_add_(0, src, msgs)
        deg.index_add_(0, dst, gate)
        deg.index_add_(0, src, gate)

        attn_agg = agg / torch.clamp(deg, min=1e-3)
        h_out = self.out_proj(torch.cat([h_nodes, attn_agg], dim=-1))
        return self.dropout(self.norm(F.gelu(h_out)))


class GATv2EdgeGraphSAGEClassifier(nn.Module):
    """2-hop Label-Free Dynamic Attention GATv2-EGraphSAGE for host-communication classification."""

    def __init__(self, edge_in_dim: int, hidden_dim: int = 128, n_heads: int = 4, num_classes: int = 15) -> None:
        super().__init__()
        self.edge_enc = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gat1 = GATv2EdgeLayer(hidden_dim, hidden_dim, hidden_dim, n_heads=n_heads)
        self.gat2 = GATv2EdgeLayer(hidden_dim, hidden_dim, hidden_dim, n_heads=n_heads)
        self.shared = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.head_multi = nn.Linear(hidden_dim, num_classes)
        self.head_bin = nn.Linear(hidden_dim, 2)

    def forward(
        self, edge_index: torch.Tensor, edge_attr: torch.Tensor, num_nodes: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.edge_enc(edge_attr)
        h0 = torch.ones((num_nodes, e.size(-1)), device=edge_attr.device, dtype=edge_attr.dtype)
        h1 = self.gat1(h0, edge_index, e)
        h2 = self.gat2(h1, edge_index, e)
        src, dst = edge_index[0], edge_index[1]
        edge_repr = torch.cat([h2[src], h2[dst], e], dim=-1)
        z = self.shared(edge_repr)
        return self.head_multi(z), edge_repr

    def forward_both(
        self, edge_index: torch.Tensor, edge_attr: torch.Tensor, num_nodes: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e = self.edge_enc(edge_attr)
        h0 = torch.ones((num_nodes, e.size(-1)), device=edge_attr.device, dtype=edge_attr.dtype)
        h1 = self.gat1(h0, edge_index, e)
        h2 = self.gat2(h1, edge_index, e)
        src, dst = edge_index[0], edge_index[1]
        z = self.shared(torch.cat([h2[src], h2[dst], e], dim=-1))
        return self.head_multi(z), self.head_bin(z), z


class BiGRUTemporalFlowEncoder(nn.Module):
    """Bidirectional GRU over local flow sequences with Residual Tabular Skip."""

    def __init__(self, in_dim: int, hidden_dim: int = 96, window_size: int = 8, num_classes: int = 15) -> None:
        super().__init__()
        self.window_size = window_size
        self.input_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.gru = nn.GRU(hidden_dim, hidden_dim // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.15)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head_multi = nn.Linear(hidden_dim, num_classes)
        self.head_bin = nn.Linear(hidden_dim, 2)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        n, _ = x.shape
        w = self.window_size
        pad = (w - (n % w)) % w
        x_pad = torch.cat([x, x[-1:].repeat(pad, 1)], dim=0) if pad > 0 else x
        h_proj = self.input_proj(x_pad)
        h_in = h_proj.view(-1, w, h_proj.size(-1))
        h_seq, _ = self.gru(h_in)
        h_flat = self.norm(h_seq.reshape(-1, h_seq.size(-1))[:n] + h_proj[:n])
        return h_flat

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_flat = self._encode(x)
        return self.head_multi(h_flat), h_flat

    def forward_both(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_flat = self._encode(x)
        return self.head_multi(h_flat), self.head_bin(h_flat), h_flat


class MaskedContrastiveAutoencoder(nn.Module):
    """Joint Self-Supervised Masked Flow Reconstruction + InfoNCE Contrastive Encoder (MAE-SSCL)."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, proj_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dim),
        )
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor, mask_ratio: float = 0.30) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.training and mask_ratio > 0:
            keep = (torch.rand_like(x) > mask_ratio).float()
            x_in = x * keep
        else:
            x_in = x
        h = self.encoder(x_in)
        x_rec = self.decoder(h)
        z = F.normalize(self.projector(h), dim=-1)
        return x_rec, z, F.normalize(h, dim=-1)

    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x_rec = self.decoder(self.encoder(x))
            return torch.mean((x - x_rec) ** 2, dim=-1)


class GatedMoEMetaRouter(nn.Module):
    """Learnable Gated Mixture-of-Experts (MoE) router combining Tabular, FT-Transformer, GATv2, and BiGRU."""

    def __init__(self, in_dim: int, num_experts: int = 4, num_classes: int = 15) -> None:
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(in_dim + num_experts * num_classes, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(64, num_experts),
        )

    def forward(self, x_feat: torch.Tensor, expert_probs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        stacked = torch.stack(expert_probs, dim=1)  # (B, E, C)
        flat_probs = stacked.view(x_feat.size(0), -1)
        gate_logits = self.gate_net(torch.cat([x_feat, flat_probs], dim=-1))
        weights = F.softmax(gate_logits, dim=-1).unsqueeze(-1)  # (B, E, 1)
        fused_prob = (stacked * weights).sum(dim=1)  # (B, C)
        return fused_prob, weights.squeeze(-1)
