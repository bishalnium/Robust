"""Dependency-valid p-value merging rules for DECT (Task 4.3).

Since `p_clf(x)` and `p_nov(x)` are evaluated on the same sample x and depend on the
same predicted class y_hat(x), they are statistically dependent. Fisher's combination
test is invalid under arbitrary dependence. We implement Vovk & Wang (Biometrika 2020)
averaging merges, which guarantee validity under arbitrary dependence.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.stats import chi2


def merge_pvalues(
    p_clf: np.ndarray,
    p_nov: np.ndarray,
    method: Literal["bonferroni", "arithmetic", "geometric", "harmonic", "fisher_ablation"] = "geometric",
    weight_clf: float = 0.5,
) -> np.ndarray:
    """Fuse classifier conformal p-value and novelty conformal p-value.

    Parameters
    ----------
    p_clf : np.ndarray
        Classifier nonconformity p-values in (0, 1].
    p_nov : np.ndarray
        Class-conditional kNN novelty p-values in (0, 1].
    method : {'bonferroni', 'arithmetic', 'geometric', 'harmonic', 'fisher_ablation'}
        Merging function.
    weight_clf : float
        Weight w in (0, 1) assigned to p_clf (1 - w assigned to p_nov).
    """
    p1 = np.clip(np.asarray(p_clf, dtype=np.float64), 1e-12, 1.0)
    p2 = np.clip(np.asarray(p_nov, dtype=np.float64), 1e-12, 1.0)
    w = float(np.clip(weight_clf, 0.01, 0.99))

    if method == "bonferroni":
        # Weighted Bonferroni: min(1, min(p1 / w, p2 / (1 - w)))
        merged = np.minimum(p1 / w, p2 / (1.0 - w))
    elif method == "arithmetic":
        # Vovk-Wang r=1 (arithmetic mean scaled by factor 2)
        merged = 2.0 * (w * p1 + (1.0 - w) * p2)
    elif method == "geometric":
        # Vovk-Wang r->0 (geometric mean scaled by e)
        merged = np.exp(1.0) * (p1**w) * (p2 ** (1.0 - w))
    elif method == "harmonic":
        # Vovk-Wang r=-1 (harmonic mean scaled by e * log(2) for K=2)
        harm = 1.0 / (w / p1 + (1.0 - w) / p2)
        merged = np.e * np.log(2.0) * harm
    elif method == "fisher_ablation":
        # Assumes independence (included strictly as an ablation comparator)
        stat = -2.0 * (np.log(p1) + np.log(p2))
        merged = chi2.sf(stat, df=4)
    else:
        raise ValueError(f"Unknown merge method: {method}")

    return np.clip(merged, 0.0, 1.0)
