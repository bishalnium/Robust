"""ROBUST v4 — 2025-2026 State-of-the-Art Multi-Modal NIDS Architectures.

Replaces outdated 2021/under-trained v3 modules with peer-reviewed 2025-2026 breakthroughs:
1. QuantilePLE + TabMPLEClassifier (ICLR 2025, Gorishniy et al.):
   Quantile Piecewise Linear Embeddings (PLE) + BatchEnsemble (k=32 implicit sub-models
   in a single forward pass), providing calibrated predictions AND free 32-head epistemic uncertainty.
2. BiMambaFlowEncoder (2025-2026 NetMamba / NIDS-Mamba paradigm):
   Pure-PyTorch Bidirectional Selective State Space Model (input-dependent selective gating
   Delta(x), B(x), C(x) + depthwise Conv1D) over TRUE chronologically-ordered flow windows (W=32).
3. ModernNCAClassifier (ICLR 2025, Ye et al.):
   Deep tabular metric-learning soft nearest-neighbor classifier excelling on imbalanced minority
   attack classes (WebAttack-XSS, WebAttack-SQLi, Infiltration-Exfil) and producing metric embeddings
   for FAISS benign-manifold novelty.
4. FullEpochMAESVDD:
   Benign-only Masked Autoencoder + InfoNCE Contrastive Projection + Deep SVDD Hypersphere Center.
5. UncertaintyGatedMetaRouter:
   OOF-trained temperature-calibrated, uncertainty-gated Mixture-of-Experts meta-router.
"""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. Quantile Piecewise Linear Embeddings (PLE) — Gorishniy et al.
# ============================================================================


def compute_quantile_bins(X_train: np.ndarray, n_bins: int = 16) -> np.ndarray:
    """Compute strictly train-fitted quantile bin edges per feature: shape (F, n_bins + 1)."""
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(X_train, qs, axis=0).T.astype(np.float32)  # (F, B+1)
    # Guarantee strictly positive bin widths to avoid division by zero on constant/sparse features
    for f in range(edges.shape[0]):
        for b in range(1, edges.shape[1]):
            if edges[f, b] <= edges[f, b - 1]:
                edges[f, b] = edges[f, b - 1] + 1e-4
    return edges


class QuantilePLE(nn.Module):
    """Piecewise Linear Numerical Embeddings (PLE) with per-feature linear projection."""

    def __init__(self, bin_edges: np.ndarray, d_embed: int = 8) -> None:
        super().__init__()
        # bin_edges: (F, B + 1)
        edges = torch.tensor(bin_edges, dtype=torch.float32)
        left = edges[:, :-1]   # (F, B)
        right = edges[:, 1:]   # (F, B)
        width = torch.clamp(right - left, min=1e-4)

        self.register_buffer("left", left)
        self.register_buffer("width", width)
        self.num_features, self.n_bins = left.shape
        self.d_embed = d_embed

        # Per-feature linear projection from B bins -> d_embed
        self.weight = nn.Parameter(torch.empty(self.num_features, self.n_bins, d_embed))
        self.bias = nn.Parameter(torch.zeros(self.num_features, d_embed))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.out_dim = self.num_features * d_embed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, F) -> (N, F, B) piecewise linear ramp in [0, 1]
        v = (x.unsqueeze(-1) - self.left.unsqueeze(0)) / self.width.unsqueeze(0)
        ple = torch.clamp(v, 0.0, 1.0)
        # Project each feature's B-dim ramp -> d_embed
        emb = torch.einsum("nfb,fbd->nfd", ple, self.weight) + self.bias.unsqueeze(0)
        return F.silu(emb).reshape(x.size(0), -1)


# ============================================================================
# 2. TabM-PLE (ICLR 2025) — BatchEnsemble Parameter-Efficient Tabular MLP
# ============================================================================


class BatchEnsembleLinear(nn.Module):
    """Parameter-efficient BatchEnsemble linear layer: k implicit sub-models in one matmul."""

    def __init__(self, in_features: int, out_features: int, k: int = 32, init_r_std: float = 0.25) -> None:
        super().__init__()
        self.k = k
        self.linear = nn.Linear(in_features, out_features, bias=False)
        # Rank-1 input scaling R (k, in), output scaling S (k, out), and per-member bias (k, out)
        self.r = nn.Parameter(torch.ones(k, in_features) + torch.randn(k, in_features) * init_r_std)
        self.s = nn.Parameter(torch.ones(k, out_features) + torch.randn(k, out_features) * init_r_std)
        self.bias = nn.Parameter(torch.zeros(k, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, k, in_features)
        h = x * self.r.unsqueeze(0)
        h = self.linear(h)
        return h * self.s.unsqueeze(0) + self.bias.unsqueeze(0)


class TabMPLEClassifier(nn.Module):
    """ICLR 2025 TabM with Quantile PLE + k=32 BatchEnsemble heads & Free Epistemic Uncertainty."""

    def __init__(
        self,
        bin_edges: np.ndarray,
        num_classes: int = 15,
        k: int = 32,
        d_embed: int = 6,
        hidden_dim: int = 384,
        n_blocks: int = 3,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.k = k
        self.num_classes = num_classes
        self.ple = QuantilePLE(bin_edges, d_embed=d_embed)
        raw_dim = bin_edges.shape[0]
        in_dim = self.ple.out_dim + raw_dim

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        # Per-member input adapter (TabM-mini / BatchEnsemble)
        self.r_in = nn.Parameter(torch.ones(k, hidden_dim) + torch.randn(k, hidden_dim) * 0.25)

        self.blocks = nn.ModuleList()
        for _ in range(n_blocks):
            self.blocks.append(
                nn.ModuleDict(
                    {
                        "fc": BatchEnsembleLinear(hidden_dim, hidden_dim, k=k, init_r_std=0.20),
                        "norm": nn.LayerNorm(hidden_dim),
                        "drop": nn.Dropout(dropout),
                    }
                )
            )
        self.head_multi = BatchEnsembleLinear(hidden_dim, num_classes, k=k, init_r_std=0.15)
        self.head_bin = BatchEnsembleLinear(hidden_dim, 2, k=k, init_r_std=0.15)

    def forward_ensemble(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns:
        - logits_multi_k: (N, k, C)
        - logits_bin_k:   (N, k, 2)
        - mean_emb:       (N, hidden_dim)
        """
        ple_feat = self.ple(x)
        h0 = self.in_proj(torch.cat([ple_feat, x], dim=-1))  # (N, H)
        h = h0.unsqueeze(1) * self.r_in.unsqueeze(0)         # (N, k, H)
        for blk in self.blocks:
            res = h
            h = blk["fc"](h)
            h = blk["norm"](h)
            h = F.silu(h)
            h = blk["drop"](h)
            h = h + res
        logits_m = self.head_multi(h)  # (N, k, C)
        logits_b = self.head_bin(h)    # (N, k, 2)
        return logits_m, logits_b, h.mean(dim=1)

    def predict_with_uncertainty(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Returns mean probabilities + free k=32 epistemic std & mutual information."""
        logits_m, logits_b, emb = self.forward_ensemble(x)
        probs_m_k = F.softmax(logits_m, dim=-1)      # (N, k, C)
        probs_b_k = F.softmax(logits_b, dim=-1)[..., 1]  # (N, k)

        mean_pm = probs_m_k.mean(dim=1)              # (N, C)
        mean_pb = 0.5 * probs_b_k.mean(dim=1) + 0.5 * (1.0 - mean_pm[:, 0])

        # Epistemic uncertainty = mutual information H(E[p]) - E[H(p)] + binary std
        ent_mean = -(mean_pm * torch.log(torch.clamp(mean_pm, min=1e-7))).sum(dim=-1)
        mean_ent = -(probs_m_k * torch.log(torch.clamp(probs_m_k, min=1e-7))).sum(dim=-1).mean(dim=1)
        mutual_info = torch.clamp(ent_mean - mean_ent, min=0.0)
        bin_std = probs_b_k.std(dim=1)

        return {
            "probs_multi": mean_pm,
            "probs_bin": mean_pb,
            "epistemic_mi": mutual_info,
            "epistemic_std": bin_std,
            "logits_multi_mean": logits_m.mean(dim=1),
            "emb": emb,
        }


# ============================================================================
# 3. BiMamba-Flow (2025-2026 NetMamba / NIDS-Mamba Selective State Space)
# ============================================================================


class SelectiveSSMBlock(nn.Module):
    """Pure-PyTorch Selective State Space (Mamba/S6) block with input-dependent gating.

    Runs in O(L) linear time over window length L (e.g. L=32 chronological flows),
    fully compatible with CUDA BF16 training AND fast local CPU inference.
    """

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, d_conv: int = 4, dropout: float = 0.12) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.d_state = d_state

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv, groups=self.d_inner, padding=d_conv - 1
        )
        # Input-dependent selective parameters: Delta, B, C
        self.x_proj = nn.Linear(self.d_inner, self.d_inner + 2 * d_state)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).unsqueeze(0).repeat(self.d_inner, 1))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model)
        self.drop = nn.Dropout(dropout)

    def _selective_scan(self, u: torch.Tensor) -> torch.Tensor:
        # u: (B, L, d_inner)
        bsz, seq_len, d_in = u.shape
        x_dbc = self.x_proj(u)
        delta, B_in, C_in = torch.split(x_dbc, [d_in, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(delta)  # (B, L, d_in) > 0
        A = -torch.exp(self.A_log)  # (d_in, d_state) < 0

        # Discretize: dA = exp(delta * A), dB_u = delta * B * u
        h = torch.zeros(bsz, d_in, self.d_state, device=u.device, dtype=u.dtype)
        ys = []
        for t in range(seq_len):
            dt = delta[:, t, :].unsqueeze(-1)              # (B, d_in, 1)
            dA = torch.exp(torch.clamp(dt * A.unsqueeze(0), min=-20.0, max=0.0))
            dBu = (dt * u[:, t, :].unsqueeze(-1)) * B_in[:, t, :].unsqueeze(1)  # (B, d_in, d_state)
            h = dA * h + dBu
            y_t = (h * C_in[:, t, :].unsqueeze(1)).sum(dim=-1)  # (B, d_in)
            ys.append(y_t)
        y = torch.stack(ys, dim=1)  # (B, L, d_in)
        return y + u * self.D.view(1, 1, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d_model)
        res = x
        h = self.norm(x)
        xz = self.in_proj(h)
        x_branch, z_gate = xz.chunk(2, dim=-1)

        # Depthwise causal conv along sequence dimension
        x_conv = self.conv1d(x_branch.transpose(1, 2))[:, :, : x.size(1)].transpose(1, 2)
        x_conv = F.silu(x_conv)

        y = self._selective_scan(x_conv)
        y = y * F.silu(z_gate)
        return res + self.drop(self.out_proj(y))


class BiMambaFlowEncoder(nn.Module):
    """Bidirectional Selective State Space Encoder (BiMamba-Flow) over chronological windows."""

    def __init__(
        self,
        bin_edges: np.ndarray,
        num_classes: int = 15,
        d_model: int = 160,
        d_state: int = 16,
        n_layers: int = 2,
        d_embed: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.ple = QuantilePLE(bin_edges, d_embed=d_embed)
        in_dim = self.ple.out_dim + bin_edges.shape[0]
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.fwd_layers = nn.ModuleList([SelectiveSSMBlock(d_model, d_state=d_state, dropout=dropout) for _ in range(n_layers)])
        self.bwd_layers = nn.ModuleList([SelectiveSSMBlock(d_model, d_state=d_state, dropout=dropout) for _ in range(n_layers)])
        self.fuse_norm = nn.LayerNorm(d_model)
        self.fuse_proj = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.head_multi = nn.Linear(d_model, num_classes)
        self.head_bin = nn.Linear(d_model, 2)

    def forward_windows(self, x_win: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x_win: (B, L, F) chronologically-ordered flow windows -> returns (B, L, C), (B, L, 2), (B, L, D)."""
        bsz, seq_len, n_feat = x_win.shape
        x_flat = x_win.reshape(bsz * seq_len, n_feat)
        ple_f = self.ple(x_flat)
        h_local = self.in_proj(torch.cat([ple_f, x_flat], dim=-1)).view(bsz, seq_len, -1)

        h_fwd = h_local
        h_bwd = torch.flip(h_local, dims=[1])
        for fl, bl in zip(self.fwd_layers, self.bwd_layers):
            h_fwd = fl(h_fwd)
            h_bwd = bl(h_bwd)
        h_bwd = torch.flip(h_bwd, dims=[1])

        h_out = self.fuse_proj(torch.cat([h_local, h_fwd, h_bwd], dim=-1)) + h_local
        h_out = self.fuse_norm(h_out)
        return self.head_multi(h_out), self.head_bin(h_out), h_out


# ============================================================================
# 4. ModernNCA (ICLR 2025) — Deep Metric Nearest-Neighbor Classifier
# ============================================================================


class ModernNCAClassifier(nn.Module):
    """ICLR 2025 ModernNCA: PLE + Residual Metric Encoder + Soft Stochastic Neighbor Attention.

    Specifically strengthens minority attack classes (WebAttack-XSS, SQLi, Infiltration)
    and produces a geometrically clean embedding space for FAISS benign-manifold OOD scoring.
    """

    def __init__(
        self,
        bin_edges: np.ndarray,
        num_classes: int = 15,
        d_embed: int = 6,
        d_metric: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.d_metric = d_metric
        self.ple = QuantilePLE(bin_edges, d_embed=d_embed)
        in_dim = self.ple.out_dim + bin_edges.shape[0]

        self.enc_in = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.res1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.res2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.metric_proj = nn.Linear(hidden_dim, d_metric)
        self.log_temp = nn.Parameter(torch.tensor(0.0))
        # Direct linear head blended with soft neighbor probabilities for stability on single queries
        self.aux_head = nn.Linear(d_metric, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc_in(torch.cat([self.ple(x), x], dim=-1))
        h = F.silu(h + self.res1(h))
        h = F.silu(h + self.res2(h))
        return self.metric_proj(h)

    def forward_nca(
        self,
        x_query: torch.Tensor,
        z_support: torch.Tensor,
        y_support: torch.Tensor,
        exclude_self: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute soft nearest-neighbor class probabilities + auxiliary logits + query metric embeddings."""
        z_q = self.encode(x_query)  # (Nq, D)
        # Squared Euclidean distance matrix: (Nq, Ns)
        dist_sq = torch.cdist(z_q, z_support, p=2.0).pow(2)
        scale = torch.exp(torch.clamp(self.log_temp, min=-2.0, max=2.5))
        attn_logits = -dist_sq * scale / math.sqrt(self.d_metric)
        if exclude_self and z_q.size(0) == z_support.size(0):
            attn_logits = attn_logits.masked_fill(
                torch.eye(z_q.size(0), device=z_q.device, dtype=torch.bool), -1e9
            )
        attn = F.softmax(attn_logits, dim=-1)  # (Nq, Ns)
        y_oh = F.one_hot(y_support, num_classes=self.num_classes).to(attn.dtype)  # (Ns, C)
        nca_probs = torch.clamp(attn @ y_oh, min=1e-7, max=1.0)
        aux_logits = self.aux_head(z_q)
        return nca_probs, aux_logits, z_q


# ============================================================================
# 5. Full-Epoch Benign-Only MAE-SVDD (Masked Autoencoder + Deep SVDD)
# ============================================================================


class FullEpochMAESVDD(nn.Module):
    """Benign-only Masked Autoencoder + InfoNCE Contrastive Projection + Deep SVDD Center."""

    def __init__(self, in_dim: int, hidden_dim: int = 192, latent_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, in_dim),
        )
        self.projector = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.register_buffer("svdd_center", torch.zeros(latent_dim))

    def forward(self, x: torch.Tensor, mask_ratio: float = 0.30) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.training and mask_ratio > 0.0:
            keep = (torch.rand_like(x) > mask_ratio).float()
            x_in = x * keep
        else:
            x_in = x
        h = self.encoder(x_in)
        x_rec = self.decoder(h)
        z_proj = F.normalize(self.projector(h), dim=-1)
        return x_rec, z_proj, h

    @torch.no_grad()
    def anomaly_components(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        x_rec = self.decoder(h)
        rec_mse = torch.mean((x - x_rec) ** 2, dim=-1)
        svdd_dist = torch.sum((h - self.svdd_center.unsqueeze(0)) ** 2, dim=-1)
        return rec_mse, svdd_dist, F.normalize(h, dim=-1)


# ============================================================================
# 6. Uncertainty-Gated OOF Meta-Router (Principled Stacking — Zero Hacks)
# ============================================================================


class UncertaintyGatedMetaRouter(nn.Module):
    """Temperature-calibrated, uncertainty-gated Mixture-of-Experts meta-router.

    Input features to the gating network:
    - Temperature-scaled log-probabilities from all E branches
    - Per-branch Shannon entropy (E)
    - TabM 32-head epistemic std & mutual info (2)
    - MAE-SVDD normalized reconstruction & hypersphere distance (2)
    Outputs calibrated fused 15-class log-probabilities and per-flow branch weights.
    """

    def __init__(self, num_experts: int = 4, num_classes: int = 15, extra_uncert_dim: int = 4) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.num_classes = num_classes
        # Per-expert learnable temperature calibration
        self.log_temps = nn.Parameter(torch.zeros(num_experts))
        # Per-class logit adjustment bias (helps minority classes without breaking calibration)
        self.class_bias = nn.Parameter(torch.zeros(num_classes))

        gate_in = num_experts * num_classes + num_experts + extra_uncert_dim
        self.gate = nn.Sequential(
            nn.Linear(gate_in, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, num_experts),
        )

    def forward(
        self,
        expert_probs: list[torch.Tensor],
        extra_uncert: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # expert_probs: list of E tensors of shape (N, C)
        cal_probs = []
        entropies = []
        for idx, p in enumerate(expert_probs):
            log_p = torch.log(torch.clamp(p, min=1e-7))
            temp = torch.exp(torch.clamp(self.log_temps[idx], min=-1.5, max=1.5))
            p_cal = F.softmax(log_p / temp, dim=-1)
            cal_probs.append(p_cal)
            ent = -(p_cal * torch.log(torch.clamp(p_cal, min=1e-7))).sum(dim=-1, keepdim=True)
            entropies.append(ent)

        stacked = torch.stack(cal_probs, dim=1)  # (N, E, C)
        gate_feat = torch.cat(
            [stacked.reshape(stacked.size(0), -1), torch.cat(entropies, dim=-1), extra_uncert],
            dim=-1,
        )
        weights = F.softmax(self.gate(gate_feat), dim=-1)  # (N, E)

        # Log-linear opinion pool + calibrated class bias
        log_stacked = torch.log(torch.clamp(stacked, min=1e-7))
        fused_logits = (log_stacked * weights.unsqueeze(-1)).sum(dim=1) + self.class_bias.unsqueeze(0)
        return fused_logits, weights
