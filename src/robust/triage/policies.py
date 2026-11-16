"""Budget-Constrained Deferral & Triage Baselines D0-D9 (Task 4.4).

Implements all 10 triage policies evaluated at equal analyst review budget B:
- D0: No deferral
- D1: Random deferral
- D2: Maximum Softmax Probability (MSP)
- D3: Predictive Shannon Entropy
- D4: Ensemble Disagreement (variance across multi-seed/sub-estimators)
- D5: Mondrian Classifier Conformal p-value (`p_clf` only)
- D6: Dual-Threshold Conformal Deferral (2026 baseline, budget-capped)
- D7: Class-Conditional Novelty Conformal p-value (`p_nov` only)
- D8: DECT (Proposed Dual-Evidence Conformal Triage: `p_clf` (+) `p_nov`)
- D9: Learned Fusion (Supervised logistic combiner trained on validation errors)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from .conformal import MondrianClassifierConformal
from .merge import merge_pvalues
from .novelty import ClassConditionalKNNNovelty


@dataclass
class TriageScores:
    """Per-sample triage priority scores for all methods D1-D9.

    Convention: LOWER score = HIGHER priority to defer to the human analyst.
    """

    yhat: np.ndarray
    prob_attack: np.ndarray
    p_clf: np.ndarray
    p_nov: np.ndarray
    knn_dist: np.ndarray
    method_scores: dict[str, np.ndarray]
    d6_unconstrained_defer_rate: float = 0.0


class DualThresholdConformalBaseline:
    """Re-implementation of Dual-Threshold Conformal Deferral (2026 baseline).

    Sets an upper threshold tau_high on attack probability using benign calibration
    flows (controlling false-escalation rate <= alpha) and a lower threshold tau_low
    using attack calibration flows (controlling threat-miss rate <= beta).
    Flows in (tau_low, tau_high) are deferred. When constrained to analyst budget B,
    flows are prioritized by distance to the nearest auto-decision threshold.
    """

    def __init__(self, alpha: float = 0.01, beta: float = 0.01) -> None:
        self.alpha = alpha
        self.beta = beta
        self.tau_high_: float = 0.90
        self.tau_low_: float = 0.10

    def fit(self, prob_attack_cal: np.ndarray, y_cal: np.ndarray) -> "DualThresholdConformalBaseline":
        ben_scores = np.sort(prob_attack_cal[y_cal == 0])
        atk_scores = np.sort(prob_attack_cal[y_cal == 1])

        if len(ben_scores) > 0:
            q_idx = min(len(ben_scores) - 1, int(np.ceil((1.0 - self.alpha) * (len(ben_scores) + 1))) - 1)
            self.tau_high_ = float(ben_scores[max(0, q_idx)])
        if len(atk_scores) > 0:
            q_idx = max(0, int(np.floor(self.beta * (len(atk_scores) + 1))) - 1)
            self.tau_low_ = float(atk_scores[min(len(atk_scores) - 1, q_idx)])

        if self.tau_low_ > self.tau_high_:
            mid = 0.5 * (self.tau_low_ + self.tau_high_)
            self.tau_low_, self.tau_high_ = mid - 0.05, mid + 0.05
        return self

    def score(self, prob_attack_test: np.ndarray) -> tuple[np.ndarray, float]:
        """Return (priority_score, unconstrained_defer_fraction)."""
        in_band = (prob_attack_test > self.tau_low_) & (prob_attack_test < self.tau_high_)
        unconstrained_rate = float(in_band.mean())

        # Priority score: flows inside the band come first (negative score proportional to how
        # deep inside the band they sit), flows outside come after.
        center = 0.5 * (self.tau_low_ + self.tau_high_)
        half_width = max(1e-6, 0.5 * (self.tau_high_ - self.tau_low_))
        priority = np.abs(prob_attack_test - center) / half_width
        return priority, unconstrained_rate


class DECTTriageEngine:
    """Unified engine fitting and scoring DECT (D8) and all baseline methods (D1-D9)."""

    def __init__(
        self,
        k_neighbors: int = 10,
        max_ref_per_class: int = 40_000,
        alpha_d6: float = 0.01,
        beta_d6: float = 0.01,
        seed: int = 42,
    ) -> None:
        self.k_neighbors = k_neighbors
        self.max_ref_per_class = max_ref_per_class
        self.alpha_d6 = alpha_d6
        self.beta_d6 = beta_d6
        self.seed = seed

        self.cp_clf_ = MondrianClassifierConformal(score_type="msp", condition_on="predicted")
        self.cp_nov_ = ClassConditionalKNNNovelty(
            k=k_neighbors, max_ref_per_class=max_ref_per_class, seed=seed
        )
        self.d6_ = DualThresholdConformalBaseline(alpha=alpha_d6, beta=beta_d6)
        self.learned_combiner_: LogisticRegression | None = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
        proba_cal: np.ndarray,
    ) -> "DECTTriageEngine":
        """Fit conformal classifier wrapper, FAISS novelty wrapper, D6, and D9 combiner."""
        if proba_cal.ndim == 1:
            proba_cal = np.column_stack([1.0 - proba_cal, proba_cal])
        yhat_cal = np.argmax(proba_cal, axis=1).astype(int)
        prob_atk_cal = proba_cal[:, 1]

        # Split calibration 80% for conformal calibration, 20% for fitting D9 learned combiner
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(len(X_cal))
        n_cp = int(0.85 * len(X_cal))
        cp_idx, comb_idx = perm[:n_cp], perm[n_cp:]

        self.cp_clf_.fit(proba_cal[cp_idx], y_cal[cp_idx])
        self.cp_nov_.fit(X_train, y_train, X_cal[cp_idx], yhat_cal[cp_idx])
        self.d6_.fit(prob_atk_cal[cp_idx], y_cal[cp_idx])

        # Fit D9 Learned Fusion on held-out calibration slice
        p_clf_comb = self.cp_clf_.score_pvalues(proba_cal[comb_idx])
        p_nov_comb, _ = self.cp_nov_.score_pvalues(X_cal[comb_idx], yhat_cal[comb_idx])
        err_comb = (yhat_cal[comb_idx] != y_cal[comb_idx]).astype(int)

        if len(np.unique(err_comb)) >= 2:
            feats_comb = np.column_stack([np.log(p_clf_comb + 1e-6), np.log(p_nov_comb + 1e-6)])
            self.learned_combiner_ = LogisticRegression(class_weight="balanced", random_state=self.seed)
            self.learned_combiner_.fit(feats_comb, err_comb)
        else:
            self.learned_combiner_ = None

        return self

    def score_all(
        self,
        X_test: np.ndarray,
        proba_test: np.ndarray,
        ensemble_std: np.ndarray | None = None,
    ) -> TriageScores:
        """Compute triage priority scores for all methods D1-D9 on X_test."""
        if proba_test.ndim == 1:
            proba_test = np.column_stack([1.0 - proba_test, proba_test])
        yhat = np.argmax(proba_test, axis=1).astype(int)
        prob_atk = proba_test[:, 1]
        msp = np.max(proba_test, axis=1)

        # Predictive entropy (higher entropy = more uncertain -> negate for ascending sort)
        p_clip = np.clip(proba_test, 1e-12, 1.0)
        entropy = -np.sum(p_clip * np.log(p_clip), axis=1)

        # Conformal p-values
        p_clf = self.cp_clf_.score_pvalues(proba_test)
        p_nov, knn_dist = self.cp_nov_.score_pvalues(X_test, yhat)

        # D6 Dual-threshold
        d6_score, d6_unconstrained = self.d6_.score(prob_atk)

        # D8 DECT merges
        p_dect_geom = merge_pvalues(p_clf, p_nov, method="geometric", weight_clf=0.5)
        p_dect_bonf = merge_pvalues(p_clf, p_nov, method="bonferroni", weight_clf=0.5)
        p_dect_arith = merge_pvalues(p_clf, p_nov, method="arithmetic", weight_clf=0.5)

        # D9 Learned combiner (predicts P(error); negate so highest P(error) is deferred first)
        if self.learned_combiner_ is not None:
            feats_te = np.column_stack([np.log(p_clf + 1e-6), np.log(p_nov + 1e-6)])
            d9_score = 1.0 - self.learned_combiner_.predict_proba(feats_te)[:, 1]
        else:
            d9_score = p_dect_geom

        rng = np.random.default_rng(self.seed)
        d1_random = rng.uniform(0.0, 1.0, size=len(X_test))
        d4_ens = -ensemble_std if ensemble_std is not None else -entropy

        method_scores = {
            "D1_Random": d1_random,
            "D2_MSP": msp,
            "D3_Entropy": -entropy,
            "D4_EnsembleDisagreement": d4_ens,
            "D5_MondrianConformal_ClfOnly": p_clf,
            "D6_DualThresholdConformal": d6_score,
            "D7_ConformalNovelty_Only": p_nov,
            "D8_DECT_Geometric": p_dect_geom,
            "D8_DECT_Bonferroni": p_dect_bonf,
            "D8_DECT_Arithmetic": p_dect_arith,
            "D9_LearnedFusion": d9_score,
        }

        return TriageScores(
            yhat=yhat,
            prob_attack=prob_atk,
            p_clf=p_clf,
            p_nov=p_nov,
            knn_dist=knn_dist,
            method_scores=method_scores,
            d6_unconstrained_defer_rate=d6_unconstrained,
        )
