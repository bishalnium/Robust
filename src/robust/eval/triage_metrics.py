"""Evaluation metrics for NIDS classification and Budget-Constrained Triage (Task 5.1/5.3).

Computes:
- Base metrics: Precision, Recall, F1, FPR, FNR, Alarms per 10k benign flows
- Triage metrics across analyst budgets B:
  - Error-Recall@B (primary metric: fraction of all classifier errors captured in deferred set)
  - FN-Recall@B & FP-Recall@B
  - Post-Triage F1, Recall, FNR, FPR (under oracle analyst & 90%-accurate imperfect analyst)
  - Held-out unseen attack family recall after triage (Protocol P2)
  - Budget-to-Safety: smallest budget B needed to achieve Post-Triage FNR <= target_fnr (e.g., 1%)
  - Area Under Risk-Coverage Curve (AURC)
- Statistical tests: Paired Wilcoxon signed-rank test + Holm-Bonferroni correction
"""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score, precision_score, recall_score


def compute_aurc(y_true: np.ndarray, yhat: np.ndarray, priority_score: np.ndarray) -> float:
    """Compute Area Under the Risk-Coverage Curve (lower is better).

    Samples with the highest priority_score (most confident / conformal) are kept first;
    samples with the lowest priority_score are deferred first.
    """
    is_err = (yhat != y_true).astype(np.float64)
    # Sort descending by priority_score (most trusted first)
    order_trusted = np.argsort(-priority_score, kind="mergesort")
    err_sorted = is_err[order_trusted]
    cum_risk = np.cumsum(err_sorted) / np.arange(1, len(err_sorted) + 1)
    return float(np.mean(cum_risk))


def compute_budget_to_safety(
    y_true: np.ndarray,
    yhat: np.ndarray,
    priority_score: np.ndarray,
    target_fnr: float = 0.01,
) -> float:
    """Find smallest analyst review budget B in [0, 1] such that post-triage FNR <= target_fnr."""
    n_attacks = int((y_true == 1).sum())
    if n_attacks == 0:
        return 0.0
    is_fn = ((y_true == 1) & (yhat == 0)).astype(np.int32)
    total_fn = int(is_fn.sum())
    max_allowed_fn = int(np.floor(target_fnr * n_attacks))
    if total_fn <= max_allowed_fn:
        return 0.0

    # Sort ascending by priority_score (deferred first)
    order_defer = np.argsort(priority_score, kind="mergesort")
    fn_captured_cum = np.cumsum(is_fn[order_defer])
    remaining_fn = total_fn - fn_captured_cum
    safe_indices = np.where(remaining_fn <= max_allowed_fn)[0]
    if len(safe_indices) == 0:
        return 1.0
    return float((safe_indices[0] + 1) / len(y_true))


def evaluate_all_triage_methods(
    y_true: np.ndarray,
    yhat: np.ndarray,
    prob_attack: np.ndarray,
    method_scores: dict[str, np.ndarray],
    budgets: list[float] = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20],
    fam_test: np.ndarray | None = None,
    held_out_family: str | None = None,
) -> dict:
    """Evaluate base classifier and all deferral methods D1-D9 across analyst budgets."""
    is_err = (yhat != y_true).astype(np.int32)
    is_fn = ((y_true == 1) & (yhat == 0)).astype(np.int32)
    is_fp = ((y_true == 0) & (yhat == 1)).astype(np.int32)

    total_err = int(is_err.sum())
    total_fn = int(is_fn.sum())
    total_fp = int(is_fp.sum())
    n_attacks = max(1, int((y_true == 1).sum()))
    n_benign = max(1, int((y_true == 0).sum()))

    conf = np.where(yhat == 1, prob_attack, 1.0 - prob_attack)
    err_conf = conf[is_err == 1]
    fn_conf = conf[is_fn == 1]

    result = {
        "n_test": int(len(y_true)),
        "n_attacks": int((y_true == 1).sum()),
        "n_benign": int((y_true == 0).sum()),
        "base_f1": float(f1_score(y_true, yhat, zero_division=0)),
        "base_precision": float(precision_score(y_true, yhat, zero_division=0)),
        "base_recall": float(recall_score(y_true, yhat, zero_division=0)),
        "base_fnr": float(total_fn / n_attacks),
        "base_fpr": float(total_fp / n_benign),
        "alarms_per_10k_benign": float(10_000.0 * total_fp / n_benign),
        "total_errors": total_err,
        "total_fn": total_fn,
        "total_fp": total_fp,
        "frac_errors_conf_ge_090": float((err_conf >= 0.90).mean()) if len(err_conf) > 0 else 0.0,
        "frac_errors_conf_ge_095": float((err_conf >= 0.95).mean()) if len(err_conf) > 0 else 0.0,
        "frac_fn_conf_ge_090": float((fn_conf >= 0.90).mean()) if len(fn_conf) > 0 else 0.0,
        "frac_fn_conf_ge_095": float((fn_conf >= 0.95).mean()) if len(fn_conf) > 0 else 0.0,
        "methods": {},
    }

    held_mask = (
        (fam_test == held_out_family)
        if (fam_test is not None and held_out_family is not None)
        else None
    )
    if held_mask is not None and np.any(held_mask):
        result["held_out_family"] = held_out_family
        result["held_out_count"] = int(held_mask.sum())
        result["held_out_base_recall"] = float((yhat[held_mask] == 1).mean())

    rng = np.random.default_rng(123)

    for m_name, score in method_scores.items():
        order = np.argsort(score, kind="mergesort")
        aurc = compute_aurc(y_true, yhat, score)
        b_safe_1pct = compute_budget_to_safety(y_true, yhat, score, target_fnr=0.01)
        b_safe_2pct = compute_budget_to_safety(y_true, yhat, score, target_fnr=0.02)

        m_entry = {
            "aurc": aurc,
            "budget_to_1pct_fnr": b_safe_1pct,
            "budget_to_2pct_fnr": b_safe_2pct,
            "by_budget": {},
        }

        for b in budgets:
            k_def = max(1, int(round(b * len(y_true))))
            def_idx = order[:k_def]

            cap_err = int(is_err[def_idx].sum())
            cap_fn = int(is_fn[def_idx].sum())
            cap_fp = int(is_fp[def_idx].sum())

            # Oracle analyst resolution
            yhat_post = yhat.copy()
            yhat_post[def_idx] = y_true[def_idx]

            # Imperfect (90% accurate) analyst sensitivity check
            yhat_imp = yhat.copy()
            correct_mask = rng.uniform(0.0, 1.0, size=k_def) <= 0.90
            yhat_imp[def_idx[correct_mask]] = y_true[def_idx[correct_mask]]
            yhat_imp[def_idx[~correct_mask]] = 1 - y_true[def_idx[~correct_mask]]

            b_dict = {
                "error_recall": float(cap_err / total_err) if total_err > 0 else 1.0,
                "fn_recall": float(cap_fn / total_fn) if total_fn > 0 else 1.0,
                "fp_recall": float(cap_fp / total_fp) if total_fp > 0 else 1.0,
                "post_f1": float(f1_score(y_true, yhat_post, zero_division=0)),
                "post_recall": float(recall_score(y_true, yhat_post, zero_division=0)),
                "post_fnr": float((total_fn - cap_fn) / n_attacks),
                "post_fpr": float((total_fp - cap_fp) / n_benign),
                "post_f1_imperfect90": float(f1_score(y_true, yhat_imp, zero_division=0)),
            }

            if held_mask is not None and np.any(held_mask):
                b_dict["held_out_post_recall"] = float((yhat_post[held_mask] == 1).mean())

            m_entry["by_budget"][f"B_{int(round(b*100))}pct"] = b_dict

        result["methods"][m_name] = m_entry

    return result


def paired_wilcoxon_holm(
    dect_scores: Sequence[float],
    baseline_dict: dict[str, Sequence[float]],
) -> dict[str, dict[str, float | bool]]:
    """Run paired Wilcoxon signed-rank tests (DECT vs each baseline) with Holm correction."""
    dect_arr = np.asarray(dect_scores, dtype=np.float64)
    raw_pvals: list[tuple[str, float, float]] = []

    for b_name, b_vals in baseline_dict.items():
        b_arr = np.asarray(b_vals, dtype=np.float64)
        diff = dect_arr - b_arr
        mean_diff = float(np.mean(diff))
        if np.allclose(diff, 0.0):
            p_val = 1.0
        else:
            try:
                _, p_val = wilcoxon(dect_arr, b_arr, zero_method="zsplit", alternative="two-sided")
                p_val = float(p_val)
            except Exception:
                p_val = 1.0
        raw_pvals.append((b_name, mean_diff, p_val))

    # Holm-Bonferroni step-down adjustment
    raw_pvals.sort(key=lambda x: x[2])
    m = len(raw_pvals)
    out: dict[str, dict[str, float | bool]] = {}
    running_max = 0.0
    for idx, (b_name, mean_diff, p_raw) in enumerate(raw_pvals):
        p_adj = min(1.0, p_raw * (m - idx))
        running_max = max(running_max, p_adj)
        out[b_name] = {
            "mean_gain": mean_diff,
            "p_raw": p_raw,
            "p_holm": running_max,
            "significant_005": bool(running_max < 0.05),
        }
    return out
