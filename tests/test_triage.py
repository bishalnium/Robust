"""Unit tests for DECT Conformal Triage, Novelty p-values, and Merging (Task 4.5)."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from robust.eval import evaluate_all_triage_methods, paired_wilcoxon_holm
from robust.triage import (
    ClassConditionalKNNNovelty,
    DECTTriageEngine,
    MondrianClassifierConformal,
    merge_pvalues,
)


def test_conformal_validity_in_distribution() -> None:
    """Under exchangeability, Mondrian conformal p-values must be approximately uniform on [0, 1]."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(2000, 8)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.8, size=2000) > 0).astype(int)

    X_tr, y_tr = X[:800], y[:800]
    X_cal, y_cal = X[800:1400], y[800:1400]
    X_te, y_te = X[1400:], y[1400:]

    clf = LogisticRegression().fit(X_tr, y_tr)
    prob_cal = clf.predict_proba(X_cal)
    prob_te = clf.predict_proba(X_te)

    cp = MondrianClassifierConformal().fit(prob_cal, y_cal)
    pvals = cp.score_pvalues(prob_te)

    assert pvals.shape == (600,)
    assert np.all((pvals > 0.0) & (pvals <= 1.0))
    # False alarm rate of p <= 0.10 under exchangeability should be close to 0.10 (within sampling tolerance)
    emp_frac_below_010 = float((pvals <= 0.10).mean())
    assert 0.05 <= emp_frac_below_010 <= 0.16


def test_dect_catches_high_confidence_unseen_attack_errors() -> None:
    """Verify DECT captures unseen OOD attacks that fool the classifier with high confidence."""
    rng = np.random.default_rng(7)
    # Benign cluster at (-2, 0), Known Attack cluster at (+2, 0)
    X_ben = rng.normal(loc=[-2.0, 0.0, 0.0, 0.0], scale=0.5, size=(1200, 4)).astype(np.float32)
    X_atk = rng.normal(loc=[2.0, 0.0, 0.0, 0.0], scale=0.5, size=(600, 4)).astype(np.float32)
    X_id = np.vstack([X_ben, X_atk])
    y_id = np.array([0] * 1200 + [1] * 600)

    perm = rng.permutation(len(X_id))
    X_id, y_id = X_id[perm], y_id[perm]
    X_tr, y_tr = X_id[:1000], y_id[:1000]
    X_cal, y_cal = X_id[1000:1400], y_id[1000:1400]
    X_te_id, y_te_id = X_id[1400:], y_id[1400:]

    # Unseen attack cluster at (-3.5, +12.0, +12.0, +12.0):
    # Because x_0 = -3.5 < 0, a linear classifier on x_0 predicts BENIGN with >99% confidence!
    # But in feature space (x_1, x_2, x_3 = +12), it is far from real BENIGN training flows!
    X_ood_atk = rng.normal(loc=[-3.5, 12.0, 12.0, 12.0], scale=0.4, size=(40, 4)).astype(np.float32)
    y_ood_atk = np.ones(40, dtype=int)

    X_te = np.vstack([X_te_id, X_ood_atk])
    y_te = np.concatenate([y_te_id, y_ood_atk])

    clf = LogisticRegression().fit(X_tr, y_tr)
    prob_cal = clf.predict_proba(X_cal)
    prob_te = clf.predict_proba(X_te)

    engine = DECTTriageEngine(k_neighbors=10, seed=42)
    engine.fit(X_tr, y_tr, X_cal, y_cal, prob_cal)
    triage_scores = engine.score_all(X_te, prob_te)

    eval_res = evaluate_all_triage_methods(
        y_true=y_te,
        yhat=triage_scores.yhat,
        prob_attack=triage_scores.prob_attack,
        method_scores=triage_scores.method_scores,
        budgets=[0.05, 0.10],
    )

    # Classifier-only conformal (D5) fails to catch the confident OOD errors at 10% budget,
    # whereas DECT (D8) captures almost all of them!
    err_rec_clf_only = eval_res["methods"]["D5_MondrianConformal_ClfOnly"]["by_budget"]["B_10pct"]["error_recall"]
    err_rec_dect = eval_res["methods"]["D8_DECT_Geometric"]["by_budget"]["B_10pct"]["error_recall"]
    assert err_rec_dect > err_rec_clf_only + 0.40
