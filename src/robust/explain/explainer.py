"""Dual-Evidence Explainability Engine: TreeSHAP + k-NN Case Evidence (Task 6.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import shap

from robust.triage.novelty import ClassConditionalKNNNovelty


@dataclass
class FlowExplanation:
    """Structured explanation for a single flow prediction & DECT triage decision."""

    predicted_label: int
    prob_attack: float
    p_clf: float
    p_nov: float
    p_fuse: float
    deferral_reason: str
    top_shap_features: list[dict[str, float | str]]
    nearest_neighbors: list[dict[str, float | int | str]]
    disclaimer: str = (
        "Feature attributions reflect statistical influence on the model's score and do not "
        "constitute causal proof of malicious intent."
    )


class DualEvidenceExplainer:
    """Combines TreeSHAP feature attributions with k-NN training neighbor evidence."""

    def __init__(
        self,
        tree_model: Any,
        feature_cols: list[str],
        novelty_scorer: ClassConditionalKNNNovelty,
        X_train_ref: np.ndarray,
        fam_train_ref: np.ndarray,
    ) -> None:
        self.tree_model = tree_model
        self.feature_cols = feature_cols
        self.novelty_scorer = novelty_scorer
        self.X_train_ref = X_train_ref
        self.fam_train_ref = fam_train_ref
        self._shap_explainer = shap.TreeExplainer(tree_model)

    def explain_flow(
        self,
        x_flow: np.ndarray,
        prob_attack: float,
        p_clf: float,
        p_nov: float,
        p_fuse: float,
        top_k_features: int = 6,
        top_m_neighbors: int = 3,
    ) -> FlowExplanation:
        """Generate a complete explanation for a single flow record."""
        x_2d = np.atleast_2d(x_flow).astype(np.float32)
        yhat = int(prob_attack >= 0.5)

        shap_vals = self._shap_explainer.shap_values(x_2d)
        if isinstance(shap_vals, list):
            sv = np.asarray(shap_vals[-1])[0]
        elif shap_vals.ndim == 3:
            sv = shap_vals[0, :, -1]
        else:
            sv = shap_vals[0]

        order = np.argsort(-np.abs(sv))[:top_k_features]
        top_shap = [
            {
                "feature": self.feature_cols[i],
                "value": float(x_2d[0, i]),
                "shap_contribution": float(sv[i]),
            }
            for i in order
        ]

        nn_indices, nn_dists = self.novelty_scorer.query_nearest_neighbors(
            x_2d[0], target_class=yhat, top_m=top_m_neighbors
        )
        neighbors = [
            {
                "train_index": int(idx),
                "family": str(self.fam_train_ref[idx]),
                "distance": float(dist),
            }
            for idx, dist in zip(nn_indices[0], nn_dists[0])
        ]

        if p_clf < 0.05 and p_nov < 0.05:
            reason = "Both classifier uncertainty and feature-space novelty are high."
        elif p_nov < p_clf and p_nov < 0.10:
            reason = (
                "High-Confidence Novelty Alert: The classifier is confident, but this flow is "
                "statistically far from training flows of its assigned class (potential unseen/shifted pattern)."
            )
        elif p_clf < 0.10:
            reason = "Classifier Boundary Alert: The flow lies near the classifier decision boundary."
        else:
            reason = "Conformal within expected in-distribution bounds."

        return FlowExplanation(
            predicted_label=yhat,
            prob_attack=float(prob_attack),
            p_clf=float(p_clf),
            p_nov=float(p_nov),
            p_fuse=float(p_fuse),
            deferral_reason=reason,
            top_shap_features=top_shap,
            nearest_neighbors=neighbors,
        )
