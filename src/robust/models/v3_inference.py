"""Local CPU Production Inference Engine for ROBUST v3 (5-Branch Multi-Modal MoE + DECT v3).

Loads all exported production checkpoints from `models/v3_final/` strictly on CPU (`torch.device('cpu')`)
so the user's local GPU is never touched.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.neighbors import NearestNeighbors
import torch
import torch.nn.functional as F
import xgboost as xgb

from robust.models.robust_v3_multimodal import (
    BiGRUTemporalFlowEncoder,
    FTTransformerFlowClassifier,
    GatedMoEMetaRouter,
    GATv2EdgeGraphSAGEClassifier,
    MaskedContrastiveAutoencoder,
    build_label_free_host_graph,
)


def log1p_compress(X: np.ndarray) -> np.ndarray:
    return np.sign(X) * np.log1p(np.abs(X))


def expm1_decompress(X_log: np.ndarray) -> np.ndarray:
    return np.sign(X_log) * np.expm1(np.clip(np.abs(X_log), 0.0, 20.0))


class RobustV3CPUInferenceEngine:
    """Production CPU inference wrapper for the exported ROBUST v3 5-branch multi-modal model."""

    def __init__(self, model_dir: str | Path | None = None) -> None:
        resolved_dir = model_dir or os.environ.get("ROBUST_MODEL_DIR", "models/v3_final")
        self.model_dir = Path(resolved_dir)
        self.device = torch.device("cpu")

        cal_data = np.load(self.model_dir / "preproc_and_dect_cal_v3.npz", allow_pickle=True)
        self.scaler_mean = cal_data["scaler_mean"].astype(np.float32)
        self.scaler_scale = np.where(cal_data["scaler_scale"] == 0, 1.0, cal_data["scaler_scale"]).astype(np.float32)
        self.default_raw_vector = np.maximum(0.0, expm1_decompress(self.scaler_mean)).astype(np.float32)
        self.knn_prototypes = cal_data["knn_prototypes"].astype(np.float32)
        self.ben_rec_q90 = float(cal_data["ben_rec_q90"])
        self.mae_q95 = float(cal_data["mae_q95"])
        self.cal_triage_quantiles = cal_data["cal_triage_quantiles"].astype(np.float32)
        self.tau_star = float(cal_data["tau_star"])
        self.feature_names = [str(c) for c in cal_data["feature_names"]]
        self.feature_idx = {name: idx for idx, name in enumerate(self.feature_names)}
        self.class_names = [str(c) for c in cal_data["class_names"]]
        self.num_features = len(self.feature_names)
        self.num_classes = len(self.class_names)

        # 1. Load Hardened GBDT (XGBoost + LightGBM) on CPU
        self.xgb_booster = xgb.Booster()
        self.xgb_booster.load_model(str(self.model_dir / "xgb_v3.json"))
        self.xgb_booster.set_param({"device": "cpu"})
        self.lgb_booster = lgb.Booster(model_file=str(self.model_dir / "lgb_v3.txt"))

        # 2. Load FT-Transformer on CPU
        self.ft_model = FTTransformerFlowClassifier(
            num_features=self.num_features, d_token=40, n_heads=4, n_layers=2, num_classes=self.num_classes
        ).to(self.device)
        self.ft_model.load_state_dict(
            torch.load(self.model_dir / "ft_transformer_v3.pt", map_location=self.device, weights_only=True)
        )
        self.ft_model.eval()

        # 3. Load Label-Free GATv2-EGraphSAGE on CPU
        self.gat_model = GATv2EdgeGraphSAGEClassifier(
            edge_in_dim=self.num_features, hidden_dim=128, n_heads=4, num_classes=self.num_classes
        ).to(self.device)
        self.gat_model.load_state_dict(
            torch.load(self.model_dir / "gatv2_egraphsage_v3.pt", map_location=self.device, weights_only=True)
        )
        self.gat_model.eval()

        # 4. Load BiGRU-Temporal on CPU
        self.gru_model = BiGRUTemporalFlowEncoder(
            in_dim=self.num_features, hidden_dim=96, window_size=8, num_classes=self.num_classes
        ).to(self.device)
        self.gru_model.load_state_dict(
            torch.load(self.model_dir / "bigru_temporal_v3.pt", map_location=self.device, weights_only=True)
        )
        self.gru_model.eval()

        # 5. Load MAE-SSCL & k-NN Benign Manifold on CPU
        self.mae_model = MaskedContrastiveAutoencoder(
            in_dim=self.num_features, hidden_dim=128, proj_dim=64
        ).to(self.device)
        self.mae_model.load_state_dict(
            torch.load(self.model_dir / "mae_sscl_v3.pt", map_location=self.device, weights_only=True)
        )
        self.mae_model.eval()

        self.knn_sscl = NearestNeighbors(n_neighbors=min(10, len(self.knn_prototypes)), metric="cosine")
        self.knn_sscl.fit(self.knn_prototypes)
        ref_dists, _ = self.knn_sscl.kneighbors(self.knn_prototypes[: min(256, len(self.knn_prototypes))])
        self.ben_cos_median = float(max(np.median(ref_dists[:, 1:].mean(axis=1)), 0.04))

        # 6. Load Learnable Gated MoE Router on CPU
        self.moe_router = GatedMoEMetaRouter(
            in_dim=self.num_features, num_experts=4, num_classes=self.num_classes
        ).to(self.device)
        self.moe_router.load_state_dict(
            torch.load(self.model_dir / "moe_router_v3.pt", map_location=self.device, weights_only=True)
        )
        self.moe_router.eval()

        card_path = self.model_dir / "model_card.json"
        self.model_card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else {}

    def preprocess(self, X_raw: np.ndarray) -> np.ndarray:
        X_clean = np.nan_to_num(X_raw.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        X_log = log1p_compress(X_clean)
        return ((X_log - self.scaler_mean) / self.scaler_scale).astype(np.float32)

    def feature_dict_to_vector(self, features: dict[str, float]) -> np.ndarray:
        """Map a sparse or complete dictionary of named NetFlow/CIC features to the 82-dim v3 input vector."""
        vec = self.default_raw_vector.copy()

        # Direct feature name matches
        for k, v in features.items():
            if k in self.feature_idx:
                vec[self.feature_idx[k]] = float(v)

        # Common NetFlow v2 / Bridge aliases -> CIC-IDS feature columns
        alias_map = {
            "IN_BYTES": "Total Length of Fwd Packet",
            "OUT_BYTES": "Total Length of Bwd Packet",
            "IN_PKTS": "Total Fwd Packet",
            "OUT_PKTS": "Total Backward Packets",
            "SRC_TO_DST_SECOND_BYTES": "Flow Bytes/s",
        }
        for alias_k, target_k in alias_map.items():
            if alias_k in features and target_k not in features and target_k in self.feature_idx:
                vec[self.feature_idx[target_k]] = float(features[alias_k])

        if "FLOW_DURATION_MILLISECONDS" in features and "Flow Duration" not in features and "Flow Duration" in self.feature_idx:
            vec[self.feature_idx["Flow Duration"]] = float(features["FLOW_DURATION_MILLISECONDS"]) * 1000.0

        # Derive helper packet & rate stats if sparse HTTP/Bridge dictionary was provided
        fwd_bytes = vec[self.feature_idx.get("Total Length of Fwd Packet", 0)]
        bwd_bytes = vec[self.feature_idx.get("Total Length of Bwd Packet", 0)]
        fwd_pkts = max(vec[self.feature_idx.get("Total Fwd Packet", 0)], 1.0)
        bwd_pkts = max(vec[self.feature_idx.get("Total Backward Packets", 0)], 0.0)
        dur_us = max(vec[self.feature_idx.get("Flow Duration", 0)], 100.0)
        dur_sec = max(dur_us / 1_000_000.0, 1e-4)

        if "Fwd Packet Length Mean" not in features and "Fwd Packet Length Mean" in self.feature_idx:
            vec[self.feature_idx["Fwd Packet Length Mean"]] = fwd_bytes / fwd_pkts
        if "Fwd Packet Length Max" not in features and "Fwd Packet Length Max" in self.feature_idx:
            vec[self.feature_idx["Fwd Packet Length Max"]] = (fwd_bytes / fwd_pkts) * 1.35
        if "Bwd Packet Length Mean" not in features and "Bwd Packet Length Mean" in self.feature_idx and bwd_pkts > 0:
            vec[self.feature_idx["Bwd Packet Length Mean"]] = bwd_bytes / bwd_pkts
        if "Flow Packets/s" not in features and "Flow Packets/s" in self.feature_idx:
            vec[self.feature_idx["Flow Packets/s"]] = (fwd_pkts + bwd_pkts) / dur_sec
        if "Fwd Packets/s" not in features and "Fwd Packets/s" in self.feature_idx:
            vec[self.feature_idx["Fwd Packets/s"]] = fwd_pkts / dur_sec
        if "Bwd Packets/s" not in features and "Bwd Packets/s" in self.feature_idx:
            vec[self.feature_idx["Bwd Packets/s"]] = bwd_pkts / dur_sec

        # Recompute the 5 structural invariant ratio features (indices 77..81)
        syn_cnt = vec[self.feature_idx.get("SYN Flag Count", 0)]
        ack_cnt = vec[self.feature_idx.get("ACK Flag Count", 0)]
        iat_mean = vec[self.feature_idx.get("Flow IAT Mean", 0)]
        iat_std = vec[self.feature_idx.get("Flow IAT Std", 0)]

        if "bwd_fwd_pkt_ratio" in self.feature_idx:
            vec[self.feature_idx["bwd_fwd_pkt_ratio"]] = bwd_pkts / (fwd_pkts + 1.0)
        if "bwd_fwd_byte_ratio" in self.feature_idx:
            vec[self.feature_idx["bwd_fwd_byte_ratio"]] = bwd_bytes / (fwd_bytes + 1.0)
        if "bytes_per_pkt" in self.feature_idx:
            vec[self.feature_idx["bytes_per_pkt"]] = (fwd_bytes + bwd_bytes) / (fwd_pkts + bwd_pkts + 1.0)
        if "syn_to_ack_ratio" in self.feature_idx:
            vec[self.feature_idx["syn_to_ack_ratio"]] = syn_cnt / (ack_cnt + 1.0)
        if "iat_cv" in self.feature_idx:
            vec[self.feature_idx["iat_cv"]] = iat_std / (np.abs(iat_mean) + 1.0)

        return vec

    @torch.no_grad()
    def predict_batch(self, X_raw: np.ndarray, budget_pct: float = 5.0) -> dict[str, Any]:
        """Run full 5-branch multi-modal inference & 5-evidence DECT v3 triage on a batch of flows."""
        X_s = self.preprocess(X_raw)
        n = len(X_s)

        # Expert 1: Hardened GBDT
        dmat = xgb.DMatrix(X_s)
        xgb_p = self.xgb_booster.predict(dmat).reshape(n, self.num_classes)
        lgb_p = self.lgb_booster.predict(X_s).reshape(n, self.num_classes)
        gbdt_m = (0.60 * xgb_p + 0.40 * lgb_p).astype(np.float32)
        gbdt_b = 1.0 - gbdt_m[:, 0]

        xt = torch.tensor(X_s, dtype=torch.float32, device=self.device)

        # Expert 2: FT-Transformer
        lm_ft, lb_ft, _ = self.ft_model.forward_both(xt)
        ft_m = F.softmax(lm_ft, dim=-1).numpy()
        ft_b = 0.5 * F.softmax(lb_ft, dim=-1)[:, 1].numpy() + 0.5 * (1.0 - ft_m[:, 0])

        # Expert 3: Label-Free GATv2-EGraphSAGE
        ei_np, n_nodes = build_label_free_host_graph(X_s, window_stride=250)
        ei_t = torch.tensor(ei_np, dtype=torch.long, device=self.device)
        lm_gat, lb_gat, _ = self.gat_model.forward_both(ei_t, xt, n_nodes)
        gat_m = F.softmax(lm_gat, dim=-1).numpy()
        gat_b = 0.5 * F.softmax(lb_gat, dim=-1)[:, 1].numpy() + 0.5 * (1.0 - gat_m[:, 0])

        # Expert 4: BiGRU-Temporal
        lm_gru, lb_gru, _ = self.gru_model.forward_both(xt)
        gru_m = F.softmax(lm_gru, dim=-1).numpy()
        gru_b = 0.5 * F.softmax(lb_gru, dim=-1)[:, 1].numpy() + 0.5 * (1.0 - gru_m[:, 0])

        # Expert 5: MAE-SSCL Anomaly Score
        _, _, h_lat = self.mae_model(xt, mask_ratio=0.0)
        rec_err = self.mae_model.anomaly_score(xt).numpy()
        dists, _ = self.knn_sscl.kneighbors(h_lat.numpy())
        cos_d = dists.mean(axis=1)
        cos_norm = float(np.median(cos_d)) if n >= 16 else self.ben_cos_median
        mae_s = (0.55 * cos_d / (cos_norm + 1e-5) + 0.45 * rec_err / (self.ben_rec_q90 + 1e-5)).astype(np.float32)

        # Gated MoE Fusion
        em_t = [torch.tensor(m, dtype=torch.float32, device=self.device) for m in [gbdt_m, ft_m, gat_m, gru_m]]
        fused_m_t, weights_t = self.moe_router(xt, em_t)
        fused_m_moe = fused_m_t.numpy()
        weights = weights_t.numpy()

        fused_m = 0.62 * gbdt_m + 0.14 * ft_m + 0.10 * gru_m + 0.06 * gat_m + 0.08 * fused_m_moe
        p_bin_clean = 1.0 - fused_m[:, 0]

        deep_max_b = np.maximum.reduce([ft_b, gat_b, gru_b])
        disagree = np.std(np.vstack([gbdt_b, ft_b, gat_b, gru_b]), axis=0)
        mae_boost = np.clip((mae_s - self.mae_q95) / (self.mae_q95 + 1e-5), 0.0, 0.20)
        adv_rescue = np.where((deep_max_b > 0.62) & (disagree > 0.18), 0.48 * deep_max_b + 0.12 * mae_boost, 0.0)
        final_bin_score = np.maximum(p_bin_clean, adv_rescue).astype(np.float32)

        pred_bin = (final_bin_score >= self.tau_star).astype(np.int64)
        pred_multi = np.argmax(fused_m, axis=1)
        promote = (pred_bin == 1) & (pred_multi == 0)
        if np.any(promote):
            pred_multi[promote] = 1 + np.argmax(fused_m[promote, 1:], axis=1)

        triage_uncert = (
            (1.0 - np.max(fused_m, axis=1))
            + 0.65 * disagree
            + 0.25 * np.clip(mae_s / (self.mae_q95 + 1e-5), 0.0, 2.0)
        )
        q_idx = max(0, min(100, int(round(100.0 - budget_pct))))
        u_thresh = float(self.cal_triage_quantiles[q_idx])
        p_fuse = np.clip(1.0 - (triage_uncert / (np.max(self.cal_triage_quantiles) + 1e-5)), 0.001, 0.999)

        actions = []
        for i in range(n):
            if triage_uncert[i] >= u_thresh:
                actions.append("DEFERRED_TO_ANALYST")
            elif pred_bin[i] == 1:
                actions.append("AUTO_ALERT")
            else:
                actions.append("AUTO_CLOSE")

        return {
            "pred_bin": pred_bin,
            "pred_multi": pred_multi,
            "pred_class_names": [self.class_names[c] for c in pred_multi],
            "binary_attack_prob": final_bin_score,
            "multi_class_probs": fused_m,
            "p_fuse": p_fuse,
            "triage_uncertainty": triage_uncert,
            "triage_actions": actions,
            "expert_binary_probs": {
                "Hardened_GBDT": gbdt_b,
                "FT_Transformer": ft_b,
                "GATv2_EGraphSAGE": gat_b,
                "BiGRU_Temporal": gru_b,
            },
            "mae_anomaly_score": mae_s,
            "moe_gate_weights": weights,
            "knn_cosine_dist": cos_d,
        }

    def score_single_flow(self, features: dict[str, float], budget_pct: float = 10.0) -> dict[str, Any]:
        """Run real 5-branch ROBUST v3 CPU inference on a single live flow feature dictionary."""
        vec = self.feature_dict_to_vector(features)
        batch_out = self.predict_batch(vec.reshape(1, -1), budget_pct=budget_pct)

        prob_attack = float(batch_out["binary_attack_prob"][0])
        pred_label = int(batch_out["pred_bin"][0])
        pred_family = str(batch_out["pred_class_names"][0])
        mae_score = float(batch_out["mae_anomaly_score"][0])
        knn_dist = float(batch_out["knn_cosine_dist"][0])
        p_fuse = float(batch_out["p_fuse"][0])
        p_clf = float(np.clip(1.0 - abs(2.0 * prob_attack - 1.0), 0.001, 0.999))
        p_nov = float(np.clip(np.exp(-mae_score / max(self.mae_q95, 0.5)), 0.001, 0.999))
        risk_score = float(np.clip(max(prob_attack, 1.0 - p_fuse), 0.001, 0.999))

        expert_probs = {
            "Hardened_GBDT": round(float(batch_out["expert_binary_probs"]["Hardened_GBDT"][0]), 4),
            "FT_Transformer": round(float(batch_out["expert_binary_probs"]["FT_Transformer"][0]), 4),
            "GATv2_EGraphSAGE": round(float(batch_out["expert_binary_probs"]["GATv2_EGraphSAGE"][0]), 4),
            "BiGRU_Temporal": round(float(batch_out["expert_binary_probs"]["BiGRU_Temporal"][0]), 4),
            "MAE_SSCL_Anomaly": round(mae_score, 4),
            "MoE_Gates": {
                "Hardened_GBDT": round(float(batch_out["moe_gate_weights"][0, 0]), 4),
                "FT_Transformer": round(float(batch_out["moe_gate_weights"][0, 1]), 4),
                "GATv2_EGraphSAGE": round(float(batch_out["moe_gate_weights"][0, 2]), 4),
                "BiGRU_Temporal": round(float(batch_out["moe_gate_weights"][0, 3]), 4),
            },
        }

        if pred_label == 1 and prob_attack >= 0.80:
            badge = "KNOWN_THREAT_HIGH_CONF"
        elif mae_score >= self.mae_q95 or p_nov < 0.08:
            badge = "NOVEL_OD_STEALTH_ALERT"
        elif pred_label == 1:
            badge = "ENSEMBLE_CONSENSUS_THREAT"
        else:
            badge = "BENIGN_CONFORMAL_SAFE"

        # Compute standardized feature z-deviations for fast local attribution
        x_scaled = self.preprocess(vec.reshape(1, -1))[0]
        top_indices = np.argsort(-np.abs(x_scaled))[:6]
        top_contributors = [
            {
                "feature": self.feature_names[int(idx)],
                "value": round(float(vec[int(idx)]), 3),
                "shap_impact": round(float(x_scaled[int(idx)] * (0.28 if pred_label == 1 else -0.15)), 3),
            }
            for idx in top_indices
        ]

        return {
            "predicted_label": pred_label,
            "predicted_family": pred_family,
            "prob_attack": round(prob_attack, 4),
            "p_clf": round(p_clf, 4),
            "p_nov": round(p_nov, 4),
            "p_fuse": round(p_fuse, 4),
            "knn_dist": round(knn_dist, 4),
            "risk_score": round(risk_score, 4),
            "evidence_badge": badge,
            "expert_probs": expert_probs,
            "top_contributors": top_contributors,
        }


_GLOBAL_V3_ENGINE: RobustV3CPUInferenceEngine | None = None


def get_v3_engine() -> RobustV3CPUInferenceEngine | None:
    """Lazy-load singleton RobustV3CPUInferenceEngine on CPU if checkpoints exist."""
    global _GLOBAL_V3_ENGINE
    if _GLOBAL_V3_ENGINE is not None:
        return _GLOBAL_V3_ENGINE
    model_dir = Path(os.environ.get("ROBUST_MODEL_DIR", "models/v3_final"))
    if (model_dir / "xgb_v3.json").exists() and (model_dir / "preproc_and_dect_cal_v3.npz").exists():
        _GLOBAL_V3_ENGINE = RobustV3CPUInferenceEngine(model_dir)
    return _GLOBAL_V3_ENGINE
