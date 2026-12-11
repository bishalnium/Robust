"""Local CPU Production Inference Engine for ROBUST v4 (2025-2026 SOTA).

Loads all exported v4 checkpoints from `models/v4_final/` strictly on CPU (`torch.device('cpu')`):
1. Hardened GBDT Trio (`xgb_v4.json`, `lgb_v4.txt`, `cat_v4.cbm`)
2. TabM-PLE (ICLR 2025, `tabm_ple_v4.pt`) with free k=32 BatchEnsemble epistemic uncertainty
3. BiMamba-Flow (`bimamba_flow_v4.pt`) Bidirectional Selective State Space encoder
4. ModernNCA (ICLR 2025, `modern_nca_v4.pt`) + FAISS IndexFlatL2 benign/attack manifolds
5. Full-Epoch MAE-SVDD (`mae_svdd_v4.pt`)
6. Uncertainty-Gated OOF Meta-Router (`meta_router_v4.pt`) + True 5-Evidence Mondrian ACI-DECT v4
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from catboost import CatBoostClassifier
import faiss
import lightgbm as lgb
import numpy as np
import torch
import torch.nn.functional as F
import xgboost as xgb

from robust.models.robust_v4_sota import (
    BiMambaFlowEncoder,
    FullEpochMAESVDD,
    ModernNCAClassifier,
    TabMPLEClassifier,
    UncertaintyGatedMetaRouter,
)
from robust.triage.aci_dect_v4 import (
    ACIDECTv4Engine,
    ACIDECTv4State,
    jensen_shannon_divergence,
)


def log1p_compress(X: np.ndarray) -> np.ndarray:
    return np.sign(X) * np.log1p(np.abs(X))


def expm1_decompress(X_log: np.ndarray) -> np.ndarray:
    return np.sign(X_log) * np.expm1(np.clip(np.abs(X_log), 0.0, 20.0))


class RobustV4CPUInferenceEngine:
    """Production CPU inference engine for ROBUST v4 (5 SOTA branches + ACI-DECT v4)."""

    def __init__(self, model_dir: str | Path | None = None) -> None:
        resolved_dir = model_dir or os.environ.get("ROBUST_V4_MODEL_DIR", "models/v4_final")
        self.model_dir = Path(resolved_dir)
        self.device = torch.device("cpu")

        cal = np.load(self.model_dir / "preproc_and_aci_dect_v4.npz", allow_pickle=True)
        self.scaler_mean = cal["scaler_mean"].astype(np.float32)
        self.scaler_scale = np.where(cal["scaler_scale"] == 0, 1.0, cal["scaler_scale"]).astype(np.float32)
        self.default_raw_vector = np.maximum(0.0, expm1_decompress(self.scaler_mean)).astype(np.float32)
        self.ple_bins = cal["ple_bins"].astype(np.float32)
        self.rec_scale = float(cal["rec_scale"])
        self.svdd_scale = float(cal["svdd_scale"])
        self.tau_star = float(cal["tau_star"])
        self.feature_names = [str(c) for c in cal["feature_names"]]
        self.feature_idx = {name: i for i, name in enumerate(self.feature_names)}
        self.class_names = [str(c) for c in cal["class_names"]]
        self.num_features = len(self.feature_names)
        self.num_classes = len(self.class_names)

        # Support bank for ModernNCA + FAISS benign/attack manifolds
        self.nca_sup_z = torch.tensor(cal["nca_sup_z"].astype(np.float32), device=self.device)
        self.nca_sup_y = torch.tensor(cal["nca_sup_y"].astype(np.int64), device=self.device)
        ben_z = np.ascontiguousarray(cal["faiss_ben_z"].astype(np.float32))
        atk_z = np.ascontiguousarray(cal["faiss_atk_z"].astype(np.float32))
        self.faiss_ben = faiss.IndexFlatL2(ben_z.shape[1])
        self.faiss_ben.add(ben_z)
        self.faiss_atk = faiss.IndexFlatL2(atk_z.shape[1])
        self.faiss_atk.add(atk_z)

        # True 5-Evidence Mondrian ACI-DECT v4 calibration state
        self.dect_v4 = ACIDECTv4Engine()
        self.dect_v4.state = ACIDECTv4State(
            cal_clf_ben=cal["cal_clf_b"].astype(np.float64),
            cal_clf_atk=cal["cal_clf_a"].astype(np.float64),
            cal_nov_ben=cal["cal_nov_b"].astype(np.float64),
            cal_nov_atk=cal["cal_nov_a"].astype(np.float64),
            cal_epi_ben=cal["cal_epi_b"].astype(np.float64),
            cal_epi_atk=cal["cal_epi_a"].astype(np.float64),
            cal_tmp_ben=cal["cal_tmp_b"].astype(np.float64),
            cal_tmp_atk=cal["cal_tmp_a"].astype(np.float64),
            cal_mae_ben=cal["cal_mae_b"].astype(np.float64),
            cal_mae_atk=cal["cal_mae_a"].astype(np.float64),
        )

        # Branch 1: Hardened GBDT Trio (XGBoost + LightGBM + CatBoost) on CPU
        self.xgb_booster = xgb.Booster()
        self.xgb_booster.load_model(str(self.model_dir / "xgb_v4.json"))
        self.xgb_booster.set_param({"device": "cpu"})
        self.lgb_booster = lgb.Booster(model_file=str(self.model_dir / "lgb_v4.txt"))
        self.cat_model = CatBoostClassifier()
        self.cat_model.load_model(str(self.model_dir / "cat_v4.cbm"))

        # Branch 2: TabM-PLE (ICLR 2025)
        self.tabm_model = TabMPLEClassifier(
            self.ple_bins, num_classes=self.num_classes, k=32, d_embed=6, hidden_dim=384, n_blocks=3, dropout=0.15
        ).to(self.device)
        self.tabm_model.load_state_dict(
            torch.load(self.model_dir / "tabm_ple_v4.pt", map_location=self.device, weights_only=True)
        )
        self.tabm_model.eval()

        # Branch 3: BiMamba-Flow (2025-2026 Selective SSM)
        self.mamba_model = BiMambaFlowEncoder(
            self.ple_bins, num_classes=self.num_classes, d_model=160, d_state=16, n_layers=2, d_embed=4, dropout=0.15
        ).to(self.device)
        self.mamba_model.load_state_dict(
            torch.load(self.model_dir / "bimamba_flow_v4.pt", map_location=self.device, weights_only=True)
        )
        self.mamba_model.eval()

        # Branch 4: ModernNCA (ICLR 2025)
        self.nca_model = ModernNCAClassifier(
            self.ple_bins, num_classes=self.num_classes, d_embed=6, d_metric=128, hidden_dim=256, dropout=0.15
        ).to(self.device)
        self.nca_model.load_state_dict(
            torch.load(self.model_dir / "modern_nca_v4.pt", map_location=self.device, weights_only=True)
        )
        self.nca_model.eval()

        # Branch 5: Full-Epoch MAE-SVDD
        self.mae_model = FullEpochMAESVDD(in_dim=self.num_features, hidden_dim=192, latent_dim=64).to(self.device)
        self.mae_model.load_state_dict(
            torch.load(self.model_dir / "mae_svdd_v4.pt", map_location=self.device, weights_only=True)
        )
        self.mae_model.eval()

        # OOF Uncertainty-Gated Meta-Router
        self.meta_router = UncertaintyGatedMetaRouter(
            num_experts=4, num_classes=self.num_classes, extra_uncert_dim=4
        ).to(self.device)
        self.meta_router.load_state_dict(
            torch.load(self.model_dir / "meta_router_v4.pt", map_location=self.device, weights_only=True)
        )
        self.meta_router.eval()

        card_path = self.model_dir / "model_card_v4.json"
        self.model_card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else {}

    def preprocess(self, X_raw: np.ndarray) -> np.ndarray:
        X_clean = np.nan_to_num(X_raw.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return ((log1p_compress(X_clean) - self.scaler_mean) / self.scaler_scale).astype(np.float32)

    @torch.no_grad()
    def predict_batch(self, X_raw: np.ndarray, budget_pct: float = 5.0) -> dict[str, Any]:
        X_s = self.preprocess(X_raw)
        n = len(X_s)

        # Branch 1: Hardened GBDT Trio
        p_xgb = self.xgb_booster.predict(xgb.DMatrix(X_s)).reshape(n, self.num_classes)
        p_lgb = self.lgb_booster.predict(X_s).reshape(n, self.num_classes)
        p_cat = self.cat_model.predict_proba(X_s).reshape(n, self.num_classes)
        pm_gbdt = (0.40 * p_xgb + 0.35 * p_lgb + 0.25 * p_cat).astype(np.float32)

        xt = torch.tensor(X_s, dtype=torch.float32, device=self.device)

        # Branch 2: TabM-PLE (k=32 BatchEnsemble + free epistemic MI)
        tm_out = self.tabm_model.predict_with_uncertainty(xt)
        pm_tm = tm_out["probs_multi"].numpy().astype(np.float32)
        mi_tm = tm_out["epistemic_mi"].numpy().astype(np.float32)
        std_tm = tm_out["epistemic_std"].numpy().astype(np.float32)

        # Branch 3: BiMamba-Flow over sequence window (pads cleanly for single or short batches)
        lm_mb, _, hw_mb = self.mamba_model.forward_windows(xt.unsqueeze(0))
        pm_mb = F.softmax(lm_mb.squeeze(0), dim=-1).numpy().astype(np.float32)
        hw_np = hw_mb.squeeze(0).numpy()
        tmp_mb = np.linalg.norm(hw_np - np.median(hw_np, axis=0, keepdims=True), axis=1).astype(np.float64)

        # Branch 4: ModernNCA + FAISS novelty
        p_n, aux_l, z_q = self.nca_model.forward_nca(xt, self.nca_sup_z, self.nca_sup_y, exclude_self=False)
        pm_nca = (0.70 * p_n + 0.30 * F.softmax(aux_l, dim=-1)).numpy().astype(np.float32)
        z_np = np.ascontiguousarray(z_q.numpy().astype(np.float32))

        # Branch 5: Full-Epoch MAE-SVDD
        rec_t, svdd_t, _ = self.mae_model.anomaly_components(xt)
        rec_norm = rec_t.numpy() / self.rec_scale
        svdd_norm = svdd_t.numpy() / self.svdd_scale
        mae_s = (0.55 * rec_norm + 0.45 * svdd_norm).astype(np.float64)

        # Uncertainty-Gated Meta-Router Fusion
        exps = [torch.tensor(m, dtype=torch.float32) for m in [pm_gbdt, pm_tm, pm_mb, pm_nca]]
        unc = torch.tensor(
            np.column_stack([mi_tm, std_tm, np.clip(rec_norm, 0, 10), np.clip(svdd_norm, 0, 10)]),
            dtype=torch.float32,
        )
        fused_logits, weights_t = self.meta_router(exps, unc)
        fused_m = F.softmax(fused_logits, dim=-1).numpy().astype(np.float32)
        p_bin = (1.0 - fused_m[:, 0]).astype(np.float32)
        pred_bin = (p_bin >= self.tau_star).astype(np.int64)
        pred_multi = np.argmax(fused_m, axis=1)
        promote = (pred_bin == 1) & (pred_multi == 0)
        if np.any(promote):
            pred_multi[promote] = 1 + np.argmax(fused_m[promote, 1:], axis=1)

        # True 5-Evidence Mondrian Conformal Triage (DECT v4)
        d_b, _ = self.faiss_ben.search(z_np, 15)
        d_a, _ = self.faiss_atk.search(z_np, 15)
        m_b = np.sqrt(np.maximum(d_b, 0.0)).mean(axis=1)
        m_a = np.sqrt(np.maximum(d_a, 0.0)).mean(axis=1)
        s_nov = np.where(pred_bin == 0, m_b, m_a - m_b).astype(np.float64)
        s_clf = np.where(pred_bin == 0, p_bin, 1.0 - p_bin).astype(np.float64)
        s_epi = (mi_tm + jensen_shannon_divergence([pm_gbdt, pm_tm, pm_mb, pm_nca])).astype(np.float64)

        dect_scores = self.dect_v4.score_p_values(pred_bin, s_clf, s_nov, s_epi, tmp_mb, mae_s)
        alpha_cut = max(0.001, min(0.50, budget_pct / 100.0))
        actions = [
            "DEFER_ANALYST" if float(dect_scores["p_fused"][i]) <= alpha_cut else ("AUTO_ATTACK" if pred_bin[i] == 1 else "AUTO_BENIGN")
            for i in range(n)
        ]

        return {
            "pred_multi": pred_multi,
            "pred_bin": pred_bin,
            "attack_prob": p_bin,
            "class_probs": fused_m,
            "class_names": [self.class_names[int(c)] for c in pred_multi],
            "p_clf": dect_scores["p_clf"],
            "p_nov": dect_scores["p_nov"],
            "p_epi": dect_scores["p_epi"],
            "p_tmp": dect_scores["p_tmp"],
            "p_mae": dect_scores["p_mae"],
            "p_fused": dect_scores["p_fused"],
            "defer_score": dect_scores["defer_score"],
            "actions": actions,
            "router_weights": weights_t.numpy(),
        }

    def feature_dict_to_vector(self, features: dict[str, float]) -> np.ndarray:
        vec = self.default_raw_vector.copy()
        for k, v in features.items():
            if k in self.feature_idx:
                vec[self.feature_idx[k]] = float(v)
        return vec

    def predict_single_flow(self, features: dict[str, float], budget_pct: float = 5.0) -> dict[str, Any]:
        vec = self.feature_dict_to_vector(features)
        out = self.predict_batch(vec.reshape(1, -1), budget_pct=budget_pct)
        return {
            "model_version": "4.0.0-l4-sota",
            "predicted_class": out["class_names"][0],
            "predicted_class_id": int(out["pred_multi"][0]),
            "is_attack": bool(out["pred_bin"][0] == 1),
            "attack_prob": round(float(out["attack_prob"][0]), 5),
            "action": out["actions"][0],
            "p_clf": round(float(out["p_clf"][0]), 5),
            "p_nov": round(float(out["p_nov"][0]), 5),
            "p_epi": round(float(out["p_epi"][0]), 5),
            "p_tmp": round(float(out["p_tmp"][0]), 5),
            "p_mae": round(float(out["p_mae"][0]), 5),
            "p_fused": round(float(out["p_fused"][0]), 5),
            "router_weights": {
                "Hardened_GBDT_Trio": round(float(out["router_weights"][0, 0]), 4),
                "TabM_PLE_ICLR25": round(float(out["router_weights"][0, 1]), 4),
                "BiMamba_Flow_SSM": round(float(out["router_weights"][0, 2]), 4),
                "ModernNCA_ICLR25": round(float(out["router_weights"][0, 3]), 4),
            },
        }


_V4_ENGINE_SINGLETON: RobustV4CPUInferenceEngine | None = None


def get_v4_engine() -> RobustV4CPUInferenceEngine:
    global _V4_ENGINE_SINGLETON
    if _V4_ENGINE_SINGLETON is None:
        _V4_ENGINE_SINGLETON = RobustV4CPUInferenceEngine()
    return _V4_ENGINE_SINGLETON
