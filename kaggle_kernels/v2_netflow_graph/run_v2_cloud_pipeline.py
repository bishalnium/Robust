"""ROBUST v2 Cloud GPU Pipeline (Kaggle / Colab GPU):
Executes Phases 8, 9, 10, and 11 on Cloud GPU with automatic checkpointing:
- Phase 8: Multi-Dataset Standardized NetFlow Ingestion & Harmonization
  (NF-UNSW-NB15-v2, NF-ToN-IoT-v2, NF-CSE-CIC-IDS2018-v2, NF-BoT-IoT-v2)
- Phase 9: Core Model 1 — E-GraphSAGE Host-Communication Graph Neural Network
- Phase 10: Core Model 2 — Self-Supervised Contrastive Benign Encoder (SSCL-IDS)
  + Multi-Network GBDT Ensemble (XGBoost + LightGBM) + 4-Evidence DECT v2 Fusion
- Phase 11: Constrained Problem-Space Adversarial Evasion Benchmark (P4-ADV)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

INPUT_ROOT = Path("/kaggle/input")
OUT_DIR = Path("/kaggle/working")
CKPT_DIR = OUT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[ROBUST v2 Cloud Runner] Using device: {DEVICE}")
if torch.cuda.is_available():
    print(f"[ROBUST v2 Cloud Runner] GPU: {torch.cuda.get_device_name(0)}")


# Unified Attack Taxonomy across all 4 NetFlow datasets
UNIFIED_FAMILY_MAP: dict[str, str] = {
    "Benign": "BENIGN",
    "BENIGN": "BENIGN",
    # DoS / DDoS
    "DoS": "DoS",
    "DDoS": "DDoS",
    "ddos": "DDoS",
    "dos": "DoS",
    # Reconnaissance / PortScan
    "Reconnaissance": "Recon_PortScan",
    "Analysis": "Recon_PortScan",
    "scanning": "Recon_PortScan",
    "Fuzzers": "Recon_PortScan",
    # BruteForce
    "Brute Force": "BruteForce",
    "FTP-BruteForce": "BruteForce",
    "SSH-Bruteforce": "BruteForce",
    "password": "BruteForce",
    # Web / Exploit
    "Exploits": "Web_Exploit",
    "xss": "Web_Exploit",
    "injection": "Web_Exploit",
    "Infilteration": "Web_Exploit",
    "Worms": "Web_Exploit",
    # Botnet / Malware / Backdoor
    "Bot": "Botnet_C2",
    "Backdoor": "Botnet_C2",
    "backdoor": "Botnet_C2",
    "Generic": "Botnet_C2",
    "Shellcode": "Botnet_C2",
    "ransomware": "Botnet_C2",
    "mitm": "Botnet_C2",
    "Theft": "Botnet_C2",
}

EXCLUDE_COLS = {
    "Label",
    "Attack",
    "Dataset",
    "Unified_Family",
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "L4_SRC_PORT",
    "L4_DST_PORT",
}


def load_netflow_datasets(max_rows_per_ds: int = 120_000) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Locate and load the 4 standardized NetFlow v2 Parquet datasets on Kaggle."""
    ds_patterns = {
        "NF_UNSW_NB15": "nfunswnb15v2",
        "NF_ToN_IoT": "nftoniotv2",
        "NF_CSE_CIC_IDS2018": "nfcsecicids2018v2",
        "NF_BoT_IoT": "nfbotiotv2",
    }
    loaded: dict[str, pd.DataFrame] = {}
    all_parquet = list(INPUT_ROOT.rglob("*.parquet"))
    print(f"Found {len(all_parquet)} parquet files under {INPUT_ROOT}")

    for ds_name, pat in ds_patterns.items():
        matches = [p for p in all_parquet if pat in str(p).lower()]
        if not matches:
            continue
        p_file = matches[0]
        df = pd.read_parquet(p_file)
        if len(df) > max_rows_per_ds:
            # Stratified sample preserving Benign and Attack families
            df = df.groupby("Attack", group_keys=False).apply(
                lambda g: g.sample(n=min(len(g), max(1500, int(max_rows_per_ds * len(g) / len(df)))), random_state=42)
            )
            if len(df) > max_rows_per_ds:
                df = df.sample(n=max_rows_per_ds, random_state=42)
        df = df.reset_index(drop=True)
        df["Dataset"] = ds_name
        df["Label"] = df["Label"].astype(int)
        df["Unified_Family"] = df["Attack"].astype(str).map(
            lambda x: UNIFIED_FAMILY_MAP.get(x, "Web_Exploit" if x != "Benign" else "BENIGN")
        )
        loaded[ds_name] = df
        print(
            f"  Loaded {ds_name} from {p_file.name}: {len(df):,} rows, "
            f"attack_rate={df['Label'].mean()*100:.1f}%, families={df['Unified_Family'].value_counts().to_dict()}"
        )

    # Compute exact intersection of numeric flow features across all 4 datasets
    common_cols = None
    for df in loaded.values():
        num_cols = {
            c for c in df.select_dtypes(include=[np.number]).columns
            if c not in EXCLUDE_COLS
        }
        common_cols = num_cols if common_cols is None else (common_cols & num_cols)

    feature_cols = sorted(list(common_cols or []))
    print(f"Shared NetFlow feature count across all {len(loaded)} networks: {len(feature_cols)}")
    return loaded, feature_cols


def build_synthetic_host_graph(df: pd.DataFrame, feature_cols: list[str], window_size: int = 2048) -> tuple[np.ndarray, int]:
    """Construct topological host-communication graph edges within temporal windows.

    When raw IPs are stripped for privacy/hygiene, hosts are identified by their
    service endpoint signature (Protocol, L4_DST_PORT or service bucket, and time-window cluster)
    so coordinated scanning, brute-force, and botnet fan-out form high-degree star/bipartite subgraphs.
    """
    n = len(df)
    if "IPV4_SRC_ADDR" in df.columns and "IPV4_DST_ADDR" in df.columns:
        src_raw = df["IPV4_SRC_ADDR"].astype(str).to_numpy()
        dst_raw = df["IPV4_DST_ADDR"].astype(str).to_numpy()
    else:
        win_id = np.arange(n) // window_size
        proto = df["PROTOCOL"].to_numpy(dtype=np.int64) if "PROTOCOL" in df.columns else np.zeros(n, dtype=np.int64)
        l7 = df["L7_PROTO"].to_numpy(dtype=np.int64) if "L7_PROTO" in df.columns else np.zeros(n, dtype=np.int64)
        in_pkts_bkt = np.clip(np.log2(1.0 + np.maximum(df[feature_cols[0]].to_numpy(dtype=np.float64), 0)).astype(int), 0, 16)
        src_raw = np.array([f"S_{w}_{p}_{b}" for w, p, b in zip(win_id, proto, in_pkts_bkt)])
        dst_raw = np.array([f"D_{w}_{p}_{l}" for w, p, l in zip(win_id, proto, l7)])

    unique_nodes, inv = np.unique(np.concatenate([src_raw, dst_raw]), return_inverse=True)
    edge_index = np.vstack([inv[:n], inv[n:]]).astype(np.int64)
    return edge_index, len(unique_nodes)


class EdgeGraphSAGELayer(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, out_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.msg_fc = nn.Linear(node_dim + edge_dim, out_dim)
        self.node_fc = nn.Linear(node_dim + out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h_nodes: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        num_nodes = h_nodes.size(0)
        msgs = F.gelu(self.msg_fc(torch.cat([h_nodes[src], edge_attr], dim=-1)))
        agg = torch.zeros(num_nodes, msgs.size(-1), device=h_nodes.device, dtype=msgs.dtype)
        deg = torch.zeros(num_nodes, 1, device=h_nodes.device, dtype=msgs.dtype)
        agg.index_add_(0, dst, msgs)
        agg.index_add_(0, src, msgs)
        deg.index_add_(0, dst, torch.ones_like(dst, dtype=msgs.dtype).unsqueeze(-1))
        deg.index_add_(0, src, torch.ones_like(src, dtype=msgs.dtype).unsqueeze(-1))
        h_out = self.norm(F.gelu(self.node_fc(torch.cat([h_nodes, agg / torch.clamp(deg, min=1.0)], dim=-1))))
        return self.dropout(h_out)


class EGraphSAGEModel(nn.Module):
    def __init__(self, edge_in_dim: int, hidden_dim: int = 128, num_classes: int = 2) -> None:
        super().__init__()
        self.edge_enc = nn.Sequential(nn.Linear(edge_in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.gnn1 = EdgeGraphSAGELayer(hidden_dim, hidden_dim, hidden_dim)
        self.gnn2 = EdgeGraphSAGELayer(hidden_dim, hidden_dim, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, edge_index: torch.Tensor, edge_attr: torch.Tensor, num_nodes: int) -> tuple[torch.Tensor, torch.Tensor]:
        e_emb = self.edge_enc(edge_attr)
        h0 = torch.ones((num_nodes, e_emb.size(-1)), device=edge_attr.device, dtype=edge_attr.dtype)
        h1 = self.gnn1(h0, edge_index, e_emb)
        h2 = self.gnn2(h1, edge_index, e_emb)
        src, dst = edge_index[0], edge_index[1]
        edge_repr = torch.cat([h2[src], h2[dst], e_emb], dim=-1)
        return self.head(edge_repr), F.normalize(edge_repr, dim=-1)


class SSCLBenignEncoder(nn.Module):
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
        self.proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, proj_dim))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.backbone(x), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(self.backbone(x)), dim=-1)


def signed_log_scale(X_tr: np.ndarray, X_other: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray], RobustScaler]:
    def _slog(arr: np.ndarray) -> np.ndarray:
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return np.sign(arr) * np.log1p(np.abs(arr))

    scaler = RobustScaler()
    X_tr_s = np.clip(scaler.fit_transform(_slog(X_tr)), -25.0, 25.0).astype(np.float32)
    others_s = [np.clip(scaler.transform(_slog(x)), -25.0, 25.0).astype(np.float32) for x in X_other]
    return X_tr_s, others_s, scaler


def train_e_graphsage(
    df_tr: pd.DataFrame,
    X_tr_s: np.ndarray,
    y_tr: np.ndarray,
    feature_cols: list[str],
    tag: str,
    epochs: int = 18,
) -> EGraphSAGEModel:
    ckpt_path = CKPT_DIR / f"e_graphsage_{tag}.pt"
    edge_idx_np, num_nodes = build_synthetic_host_graph(df_tr, feature_cols)
    model = EGraphSAGEModel(edge_in_dim=X_tr_s.shape[1], hidden_dim=128, num_classes=2).to(DEVICE)

    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
        print(f"  [Checkpoint Restored] Loaded {ckpt_path.name}")
        return model

    edge_idx_t = torch.from_numpy(edge_idx_np).to(DEVICE)
    edge_attr_t = torch.from_numpy(X_tr_s).to(DEVICE)
    y_t = torch.from_numpy(y_tr.astype(np.int64)).to(DEVICE)

    pos_weight = float((y_tr == 0).sum()) / max(float((y_tr == 1).sum()), 1.0)
    weights = torch.tensor([1.0, np.clip(pos_weight, 0.5, 5.0)], dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    model.train()
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        logits, _ = model(edge_idx_t, edge_attr_t, num_nodes)
        loss = criterion(logits, y_t)
        loss.backward()
        opt.step()

    torch.save(model.state_dict(), ckpt_path)
    return model


@torch.no_grad()
def predict_e_graphsage(
    model: EGraphSAGEModel,
    df_eval: pd.DataFrame,
    X_eval_s: np.ndarray,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    edge_idx_np, num_nodes = build_synthetic_host_graph(df_eval, feature_cols)
    edge_idx_t = torch.from_numpy(edge_idx_np).to(DEVICE)
    edge_attr_t = torch.from_numpy(X_eval_s).to(DEVICE)
    logits, edge_emb = model(edge_idx_t, edge_attr_t, num_nodes)
    probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
    return probs, edge_emb.cpu().numpy()


def train_sscl_benign_encoder(X_tr_benign: np.ndarray, tag: str, epochs: int = 12, batch_size: int = 1024) -> SSCLBenignEncoder:
    """Train Self-Supervised Contrastive Encoder strictly on BENIGN traffic."""
    ckpt_path = CKPT_DIR / f"sscl_encoder_{tag}.pt"
    model = SSCLBenignEncoder(in_dim=X_tr_benign.shape[1], hidden_dim=128, proj_dim=64).to(DEVICE)
    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
        return model

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    x_tensor = torch.from_numpy(X_tr_benign).to(DEVICE)
    n = len(x_tensor)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, min(n, 24_576), batch_size):
            b = x_tensor[perm[i : i + batch_size]]
            if len(b) < 32:
                continue
            # View 1: feature dropout mask + small Gaussian jitter
            mask1 = (torch.rand_like(b) > 0.15).float()
            v1 = b * mask1 + 0.05 * torch.randn_like(b)
            # View 2: stronger feature mask + jitter
            mask2 = (torch.rand_like(b) > 0.20).float()
            v2 = b * mask2 + 0.08 * torch.randn_like(b)

            z1, z2 = model(v1), model(v2)
            bs = z1.size(0)
            z = torch.cat([z1, z2], dim=0)
            sim = torch.matmul(z, z.T) / 0.15
            sim.masked_fill_(torch.eye(2 * bs, device=DEVICE, dtype=torch.bool), -1e9)
            lbl = torch.cat([torch.arange(bs, 2 * bs), torch.arange(0, bs)], dim=0).to(DEVICE)
            loss = F.cross_entropy(sim, lbl)
            opt.zero_grad()
            loss.backward()
            opt.step()

    torch.save(model.state_dict(), ckpt_path)
    return model


def mondrian_pvalues(cal_scores: np.ndarray, cal_yhat: np.ndarray, test_scores: np.ndarray, test_yhat: np.ndarray) -> np.ndarray:
    pvals = np.ones(len(test_scores), dtype=np.float64)
    for c in [0, 1]:
        c_cal = np.sort(cal_scores[cal_yhat == c])
        m_te = test_yhat == c
        if len(c_cal) == 0 or not np.any(m_te):
            continue
        idx = np.searchsorted(c_cal, test_scores[m_te], side="left")
        ge = len(c_cal) - idx
        pvals[m_te] = (1.0 + ge) / (len(c_cal) + 1.0)
    return pvals


def evaluate_dect_v2_four_evidence(
    X_tr_s: np.ndarray,
    y_tr: np.ndarray,
    X_cal_s: np.ndarray,
    y_cal: np.ndarray,
    X_te_s: np.ndarray,
    y_te: np.ndarray,
    prob_gbdt_cal: np.ndarray,
    prob_gbdt_te: np.ndarray,
    prob_gnn_cal: np.ndarray,
    prob_gnn_te: np.ndarray,
    sscl_model: SSCLBenignEncoder,
    budgets: list[float] = [0.01, 0.02, 0.05, 0.10],
) -> dict[str, Any]:
    """Compute 4-Evidence DECT v2 fusion:
    1. p_clf (GBDT Ensemble boundary nonconformity)
    2. p_gnn (E-GraphSAGE topological nonconformity)
    3. p_ssl (SSCL-IDS Contrastive benign-manifold distance)
    4. p_nov (k-NN raw log-feature geometric distance)
    """
    # Hybrid prediction probability (GBDT + E-GraphSAGE)
    prob_ens_cal = 0.65 * prob_gbdt_cal + 0.35 * prob_gnn_cal
    prob_ens_te = 0.65 * prob_gbdt_te + 0.35 * prob_gnn_te

    yhat_cal = (prob_ens_cal >= 0.5).astype(int)
    yhat_te = (prob_ens_te >= 0.5).astype(int)

    # Evidence 1: Classifier boundary nonconformity
    a_clf_cal = np.where(yhat_cal == 1, 1.0 - prob_gbdt_cal, prob_gbdt_cal)
    a_clf_te = np.where(yhat_te == 1, 1.0 - prob_gbdt_te, prob_gbdt_te)
    p_clf = mondrian_pvalues(a_clf_cal, yhat_cal, a_clf_te, yhat_te)

    # Evidence 2: E-GraphSAGE topological nonconformity
    a_gnn_cal = np.where(yhat_cal == 1, 1.0 - prob_gnn_cal, prob_gnn_cal)
    a_gnn_te = np.where(yhat_te == 1, 1.0 - prob_gnn_te, prob_gnn_te)
    p_gnn = mondrian_pvalues(a_gnn_cal, yhat_cal, a_gnn_te, yhat_te)

    # Evidence 3: SSCL Contrastive Benign-Manifold Novelty (p_ssl)
    sscl_model.eval()
    with torch.no_grad():
        ben_idx = np.where(y_tr == 0)[0]
        if len(ben_idx) > 15_000:
            ben_idx = np.random.default_rng(42).choice(ben_idx, size=15_000, replace=False)
        z_ben_ref = sscl_model.encode(torch.from_numpy(X_tr_s[ben_idx]).to(DEVICE)).cpu().numpy()
        z_cal = sscl_model.encode(torch.from_numpy(X_cal_s).to(DEVICE)).cpu().numpy()
        z_te = sscl_model.encode(torch.from_numpy(X_te_s).to(DEVICE)).cpu().numpy()

    nn_ssl = NearestNeighbors(n_neighbors=10, metric="euclidean", n_jobs=-1).fit(z_ben_ref)
    d_ssl_cal = nn_ssl.kneighbors(z_cal)[0].mean(axis=1)
    d_ssl_te = nn_ssl.kneighbors(z_te)[0].mean(axis=1)
    # Decision-targeted: high distance from benign manifold is anomalous when predicted benign (yhat=0),
    # whereas low distance to benign manifold is anomalous when predicted attack (yhat=1)
    s_ssl_cal = np.where(yhat_cal == 0, d_ssl_cal, -d_ssl_cal)
    s_ssl_te = np.where(yhat_te == 0, d_ssl_te, -d_ssl_te)
    p_ssl = mondrian_pvalues(s_ssl_cal, yhat_cal, s_ssl_te, yhat_te)

    # Evidence 4: Raw log-feature k-NN novelty (p_nov)
    nn_nov = NearestNeighbors(n_neighbors=10, metric="euclidean", n_jobs=-1).fit(X_tr_s[ben_idx])
    d_nov_cal = nn_nov.kneighbors(X_cal_s)[0].mean(axis=1)
    d_nov_te = nn_nov.kneighbors(X_te_s)[0].mean(axis=1)
    s_nov_cal = np.where(yhat_cal == 0, d_nov_cal, -d_nov_cal)
    s_nov_te = np.where(yhat_te == 0, d_nov_te, -d_nov_te)
    p_nov = mondrian_pvalues(s_nov_cal, yhat_cal, s_nov_te, yhat_te)

    # Vovk-Wang Dependency-Valid 4-Evidence Geometric Merge
    p_dect_v1 = np.minimum(1.0, np.e * np.power(np.maximum(p_clf * p_nov, 1e-12), 0.5))
    p_dect_v2 = np.minimum(1.0, np.e * np.power(np.maximum(p_clf * p_gnn * p_ssl * p_nov, 1e-16), 0.25))

    errors = (yhat_te != y_te).astype(int)
    fn_mask = (y_te == 1) & (yhat_te == 0)
    total_errors = int(errors.sum())

    budget_results = {}
    for b in budgets:
        k = max(1, int(round(b * len(y_te))))
        b_key = f"B_{int(b*100)}pct"
        budget_results[b_key] = {}
        for m_name, p_arr in [
            ("D5_ClfOnly", p_clf),
            ("D7_NovOnly", p_nov),
            ("D8_DECT_v1_2Ev", p_dect_v1),
            ("D10_DECT_v2_4Ev_Graph_SSCL", p_dect_v2),
        ]:
            order = np.argsort(p_arr)
            def_idx = order[:k]
            err_cap = int(errors[def_idx].sum())
            err_rec = float(err_cap / total_errors) if total_errors > 0 else 1.0
            y_corr = yhat_te.copy()
            y_corr[def_idx] = y_te[def_idx]
            post_f1 = float(f1_score(y_te, y_corr, zero_division=0))
            budget_results[b_key][m_name] = {
                "error_recall": round(err_rec, 4),
                "post_triage_f1": round(post_f1, 4),
            }

    return {
        "gbdt_only_f1": round(float(f1_score(y_te, (prob_gbdt_te >= 0.5).astype(int), zero_division=0)), 4),
        "gbdt_only_recall": round(float(recall_score(y_te, (prob_gbdt_te >= 0.5).astype(int), zero_division=0)), 4),
        "e_graphsage_f1": round(float(f1_score(y_te, (prob_gnn_te >= 0.5).astype(int), zero_division=0)), 4),
        "e_graphsage_recall": round(float(recall_score(y_te, (prob_gnn_te >= 0.5).astype(int), zero_division=0)), 4),
        "hybrid_ensemble_f1": round(float(f1_score(y_te, yhat_te, zero_division=0)), 4),
        "hybrid_ensemble_recall": round(float(recall_score(y_te, yhat_te, zero_division=0)), 4),
        "total_test_flows": int(len(y_te)),
        "total_errors": total_errors,
        "frac_fn_conf_ge_090": round(float((prob_ens_te[fn_mask] <= 0.10).mean()) if fn_mask.any() else 0.0, 4),
        "triage_by_budget": budget_results,
    }


def apply_constrained_evasion_netflow(df: pd.DataFrame, feature_cols: list[str], delay_mult: float, pad_bytes: float) -> np.ndarray:
    """Apply Catillo et al. (ARES 2024) physical monotonicity constraints to NetFlow test records."""
    X = df[feature_cols].to_numpy(dtype=np.float64).copy()
    c2i = {c: i for i, c in enumerate(feature_cols)}
    atk = np.where(df["Label"].to_numpy() == 1)[0]
    if len(atk) == 0:
        return X.astype(np.float32)

    if "FLOW_DURATION_MILLISECONDS" in c2i:
        j = c2i["FLOW_DURATION_MILLISECONDS"]
        X[atk, j] = np.maximum(X[atk, j] * delay_mult, X[atk, j] + 100.0)
    if "IN_PKTS" in c2i:
        X[atk, c2i["IN_PKTS"]] += 2.0
    if "IN_BYTES" in c2i:
        X[atk, c2i["IN_BYTES"]] += 2.0 * pad_bytes
    if "MAX_IP_PKT_LEN" in c2i:
        X[atk, c2i["MAX_IP_PKT_LEN"]] = np.maximum(X[atk, c2i["MAX_IP_PKT_LEN"]], pad_bytes)
    if "IN_BYTES" in c2i and "FLOW_DURATION_MILLISECONDS" in c2i:
        dur_s = np.maximum(X[atk, c2i["FLOW_DURATION_MILLISECONDS"]] / 1000.0, 1e-3)
        if "SRC_TO_DST_SECOND_BYTES" in c2i:
            X[atk, c2i["SRC_TO_DST_SECOND_BYTES"]] = X[atk, c2i["IN_BYTES"]] / dur_s
        if "SRC_TO_DST_AVG_THROUGHPUT" in c2i:
            X[atk, c2i["SRC_TO_DST_AVG_THROUGHPUT"]] = (X[atk, c2i["IN_BYTES"]] * 8.0) / dur_s

    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def main() -> None:
    t0 = time.time()
    datasets, feat_cols = load_netflow_datasets(max_rows_per_ds=80_000)

    results: dict[str, Any] = {
        "shared_netflow_features": feat_cols,
        "dataset_summaries": {
            k: {
                "rows": int(len(df)),
                "attack_rate": round(float(df["Label"].mean()), 4),
                "families": {str(fk): int(fv) for fk, fv in df["Unified_Family"].value_counts().items()},
            }
            for k, df in datasets.items()
        },
        "p1_per_dataset_chronological": {},
        "p3_lodo_cross_network": {},
        "p4_constrained_adversarial": {},
    }

    # 1. Per-Dataset Chronological Evaluation (P1) across all 4 NetFlow networks
    for ds_name, df in datasets.items():
        print(f"\n=== [P1 Chronological] Evaluating {ds_name} ===")
        n = len(df)
        i_tr = int(0.60 * n)
        i_cal = int(0.80 * n)
        df_tr, df_cal, df_te = df.iloc[:i_tr], df.iloc[i_tr:i_cal], df.iloc[i_cal:]

        X_tr = df_tr[feat_cols].to_numpy(dtype=np.float32)
        X_cal = df_cal[feat_cols].to_numpy(dtype=np.float32)
        X_te = df_te[feat_cols].to_numpy(dtype=np.float32)
        y_tr, y_cal, y_te = df_tr["Label"].to_numpy(), df_cal["Label"].to_numpy(), df_te["Label"].to_numpy()

        X_tr_s, [X_cal_s, X_te_s], scaler = signed_log_scale(X_tr, [X_cal, X_te])

        # GBDT Ensemble (XGBoost + LightGBM)
        xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, tree_method="hist", device="cuda" if torch.cuda.is_available() else "cpu", random_state=42)
        lgb = LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, random_state=42, verbose=-1)
        xgb.fit(X_tr_s, y_tr)
        lgb.fit(X_tr_s, y_tr)

        prob_gbdt_cal = 0.5 * xgb.predict_proba(X_cal_s)[:, 1] + 0.5 * lgb.predict_proba(X_cal_s)[:, 1]
        prob_gbdt_te = 0.5 * xgb.predict_proba(X_te_s)[:, 1] + 0.5 * lgb.predict_proba(X_te_s)[:, 1]

        # E-GraphSAGE
        gnn = train_e_graphsage(df_tr, X_tr_s, y_tr, feat_cols, tag=f"p1_{ds_name}")
        prob_gnn_cal, _ = predict_e_graphsage(gnn, df_cal, X_cal_s, feat_cols)
        prob_gnn_te, _ = predict_e_graphsage(gnn, df_te, X_te_s, feat_cols)

        # SSCL Benign Encoder
        sscl = train_sscl_benign_encoder(X_tr_s[y_tr == 0], tag=f"p1_{ds_name}")

        res_p1 = evaluate_dect_v2_four_evidence(
            X_tr_s, y_tr, X_cal_s, y_cal, X_te_s, y_te,
            prob_gbdt_cal, prob_gbdt_te, prob_gnn_cal, prob_gnn_te, sscl
        )
        results["p1_per_dataset_chronological"][ds_name] = res_p1
        print(
            f"  [{ds_name}] GBDT F1={res_p1['gbdt_only_f1']*100:.2f}%, "
            f"E-GraphSAGE F1={res_p1['e_graphsage_f1']*100:.2f}%, "
            f"Hybrid F1={res_p1['hybrid_ensemble_f1']*100:.2f}% | "
            f"ErrRecall@5%: ClfOnly={res_p1['triage_by_budget']['B_5pct']['D5_ClfOnly']['error_recall']*100:.1f}% -> "
            f"DECTv2={res_p1['triage_by_budget']['B_5pct']['D10_DECT_v2_4Ev_Graph_SSCL']['error_recall']*100:.1f}%"
        )

        # Run P4 Constrained Adversarial Evasion on NF_UNSW_NB15 and NF_CSE_CIC_IDS2018
        if ds_name in ("NF_UNSW_NB15", "NF_CSE_CIC_IDS2018"):
            adv_dict = {}
            for tag_adv, d_mult, pad_b in [("Moderate_Delay2.5x_Pad128B", 2.5, 128.0), ("Heavy_Delay5x_Pad512B", 5.0, 512.0)]:
                X_te_adv_raw = apply_constrained_evasion_netflow(df_te, feat_cols, delay_mult=d_mult, pad_bytes=pad_b)
                X_te_adv_s = np.clip(scaler.transform(np.sign(X_te_adv_raw) * np.log1p(np.abs(X_te_adv_raw))), -25.0, 25.0).astype(np.float32)
                prob_gbdt_adv = 0.5 * xgb.predict_proba(X_te_adv_s)[:, 1] + 0.5 * lgb.predict_proba(X_te_adv_s)[:, 1]
                prob_gnn_adv, _ = predict_e_graphsage(gnn, df_te, X_te_adv_s, feat_cols)
                res_adv = evaluate_dect_v2_four_evidence(
                    X_tr_s, y_tr, X_cal_s, y_cal, X_te_adv_s, y_te,
                    prob_gbdt_cal, prob_gbdt_adv, prob_gnn_cal, prob_gnn_adv, sscl
                )
                adv_dict[tag_adv] = res_adv
                print(
                    f"  [P4-ADV {ds_name} {tag_adv}] GBDT Recall={res_adv['gbdt_only_recall']*100:.1f}% vs "
                    f"E-GraphSAGE Recall={res_adv['e_graphsage_recall']*100:.1f}% | "
                    f"DECTv2 Post-Triage F1@5%={res_adv['triage_by_budget']['B_5pct']['D10_DECT_v2_4Ev_Graph_SSCL']['post_triage_f1']*100:.1f}%"
                )
            results["p4_constrained_adversarial"][ds_name] = adv_dict

    # 2. Protocol P3-LODO (Leave-One-Dataset-Out Cross-Network Generalization)
    ds_names = list(datasets.keys())
    for held_out_ds in ds_names:
        print(f"\n=== [P3-LODO Cross-Network] Held-Out Target Network: {held_out_ds} ===")
        source_dfs = [datasets[k].sample(n=min(35_000, len(datasets[k])), random_state=42) for k in ds_names if k != held_out_ds]
        df_source = pd.concat(source_dfs, axis=0).sample(frac=1.0, random_state=42).reset_index(drop=True)
        df_target = datasets[held_out_ds].sample(n=min(40_000, len(datasets[held_out_ds])), random_state=42).reset_index(drop=True)

        # Target-manifold recalibration split (1,500 target flows for reference/calibration, rest for testing)
        df_tr = df_source.iloc[: int(0.85 * len(df_source))]
        df_cal = df_target.iloc[:1500]
        df_te = df_target.iloc[1500:]

        X_tr = df_tr[feat_cols].to_numpy(dtype=np.float32)
        X_cal = df_cal[feat_cols].to_numpy(dtype=np.float32)
        X_te = df_te[feat_cols].to_numpy(dtype=np.float32)
        y_tr, y_cal, y_te = df_tr["Label"].to_numpy(), df_cal["Label"].to_numpy(), df_te["Label"].to_numpy()

        X_tr_s, [X_cal_s, X_te_s], _ = signed_log_scale(X_tr, [X_cal, X_te])

        xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, tree_method="hist", device="cuda" if torch.cuda.is_available() else "cpu", random_state=42)
        lgb = LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, random_state=42, verbose=-1)
        xgb.fit(X_tr_s, y_tr)
        lgb.fit(X_tr_s, y_tr)

        prob_gbdt_cal = 0.5 * xgb.predict_proba(X_cal_s)[:, 1] + 0.5 * lgb.predict_proba(X_cal_s)[:, 1]
        prob_gbdt_te = 0.5 * xgb.predict_proba(X_te_s)[:, 1] + 0.5 * lgb.predict_proba(X_te_s)[:, 1]

        gnn = train_e_graphsage(df_tr, X_tr_s, y_tr, feat_cols, tag=f"lodo_{held_out_ds}")
        prob_gnn_cal, _ = predict_e_graphsage(gnn, df_cal, X_cal_s, feat_cols)
        prob_gnn_te, _ = predict_e_graphsage(gnn, df_te, X_te_s, feat_cols)

        sscl = train_sscl_benign_encoder(X_tr_s[y_tr == 0], tag=f"lodo_{held_out_ds}")

        # Use half of the 1500 target calibration flows as target benign reference for kNN/SSCL
        mid = len(X_cal_s) // 2
        X_ref_lodo = np.vstack([X_tr_s[:10000], X_cal_s[:mid]])
        y_ref_lodo = np.concatenate([y_tr[:10000], y_cal[:mid]])

        res_lodo = evaluate_dect_v2_four_evidence(
            X_ref_lodo, y_ref_lodo,
            X_cal_s[mid:], y_cal[mid:],
            X_te_s, y_te,
            prob_gbdt_cal[mid:], prob_gbdt_te,
            prob_gnn_cal[mid:], prob_gnn_te,
            sscl,
        )
        results["p3_lodo_cross_network"][held_out_ds] = res_lodo
        print(
            f"  [LODO -> {held_out_ds}] GBDT F1={res_lodo['gbdt_only_f1']*100:.1f}%, "
            f"E-GraphSAGE F1={res_lodo['e_graphsage_f1']*100:.1f}%, "
            f"Hybrid F1={res_lodo['hybrid_ensemble_f1']*100:.1f}% | "
            f"ErrRecall@5%: ClfOnly={res_lodo['triage_by_budget']['B_5pct']['D5_ClfOnly']['error_recall']*100:.1f}% -> "
            f"DECTv2={res_lodo['triage_by_budget']['B_5pct']['D10_DECT_v2_4Ev_Graph_SSCL']['error_recall']*100:.1f}% "
            f"(Post-Triage F1={res_lodo['triage_by_budget']['B_5pct']['D10_DECT_v2_4Ev_Graph_SSCL']['post_triage_f1']*100:.1f}%)"
        )

    results["total_elapsed_sec"] = round(time.time() - t0, 2)
    out_file = OUT_DIR / "v2_netflow_graph_sscl_results.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved complete ROBUST v2 cloud results to {out_file} in {results['total_elapsed_sec']}s")


if __name__ == "__main__":
    main()
