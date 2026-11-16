"""Unit tests for DualEvidenceExplainer, Risk Scoring, and Analyst Copilot (Tasks 6.1, 6.2)."""

from __future__ import annotations

import numpy as np
import xgboost as xgb

from robust.copilot import AnalystCopilot
from robust.explain import DualEvidenceExplainer
from robust.risk import compute_risk_score
from robust.triage import ClassConditionalKNNNovelty


def test_explainer_and_copilot_end_to_end() -> None:
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(200, 6)).astype(np.float32)
    y_tr = (X_tr[:, 0] > 0).astype(int)
    fam_tr = np.where(y_tr == 1, "DoS", "BENIGN")

    X_cal = rng.normal(size=(80, 6)).astype(np.float32)
    y_cal = (X_cal[:, 0] > 0).astype(int)

    clf = xgb.XGBClassifier(n_estimators=20, max_depth=3, random_state=42)
    clf.fit(X_tr, y_tr)
    yhat_cal = clf.predict(X_cal)

    nov = ClassConditionalKNNNovelty(k=5, seed=42).fit(X_tr, y_tr, X_cal, yhat_cal)
    feat_cols = ["Flow Duration", "Total Fwd Packets", "Flow Bytes/s", "Flow IAT Mean", "Dst Port", "RST Flag Count"]

    explainer = DualEvidenceExplainer(
        tree_model=clf,
        feature_cols=feat_cols,
        novelty_scorer=nov,
        X_train_ref=X_tr,
        fam_train_ref=fam_tr,
    )

    x_sample = np.array([2.5, 10.0, 500.0, 1.2, 80.0, 0.0], dtype=np.float32)
    exp = explainer.explain_flow(
        x_flow=x_sample,
        prob_attack=0.92,
        p_clf=0.45,
        p_nov=0.012,
        p_fuse=0.024,
        top_k_features=4,
        top_m_neighbors=3,
    )

    assert len(exp.top_shap_features) == 4
    assert len(exp.nearest_neighbors) == 3
    assert "High-Confidence Novelty Alert" in exp.deferral_reason

    risk = compute_risk_score(exp.prob_attack, exp.p_nov, predicted_family="DoS")
    assert 0.0 <= float(risk) <= 100.0

    copilot = AnalystCopilot()
    brief = copilot.generate_brief(exp, predicted_family="DoS")
    assert "DECT Deferred" in brief.headline
    assert any(m["id"] == "DECT-NOVELTY-SOP" for m in brief.mitre_matches)
    assert len(brief.recommended_actions) >= 2
