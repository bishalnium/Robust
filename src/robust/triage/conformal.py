"""Evidence A: Mondrian (Class-Conditional) Classifier Conformal p-values (Task 4.1)."""

from __future__ import annotations

from typing import Literal

import numpy as np


class MondrianClassifierConformal:
    """Computes class-conditional (Mondrian by predicted label) conformal p-values.

    Given predicted probabilities P(y | x), defines nonconformity:
    - 'msp': a(x) = 1 - P(y_hat | x)
    - 'margin': a(x) = 1 - (P(y_hat | x) - max_{c != y_hat} P(c | x))

    For a test sample x with predicted label y_hat = c, its conformal p-value is:
        p_clf(x) = (1 + #{i in C_c : a_i >= a(x)}) / (|C_c| + 1)
    where C_c is the subset of calibration samples with predicted label c (or true label c).
    """

    def __init__(
        self,
        score_type: Literal["msp", "margin"] = "msp",
        condition_on: Literal["predicted", "true"] = "predicted",
    ) -> None:
        self.score_type = score_type
        self.condition_on = condition_on
        self.cal_scores_by_class_: dict[int, np.ndarray] = {}
        self.global_cal_scores_: np.ndarray = np.array([], dtype=np.float64)

    def _nonconformity(self, proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if proba.ndim == 1:
            proba = np.column_stack([1.0 - proba, proba])
        yhat = np.argmax(proba, axis=1).astype(int)
        top1 = np.max(proba, axis=1)
        if self.score_type == "msp":
            nc = 1.0 - top1
        elif self.score_type == "margin":
            part = np.partition(proba, -2, axis=1)
            top2 = part[:, -2]
            nc = 1.0 - (top1 - top2)
        else:
            raise ValueError(f"Unknown score_type: {self.score_type}")
        return yhat, nc.astype(np.float64)

    def fit(self, proba_cal: np.ndarray, y_cal: np.ndarray | None = None) -> "MondrianClassifierConformal":
        """Calibrate nonconformity score quantiles per class."""
        yhat_cal, nc_cal = self._nonconformity(proba_cal)
        self.global_cal_scores_ = np.sort(nc_cal)

        cond_labels = yhat_cal if (self.condition_on == "predicted" or y_cal is None) else y_cal.astype(int)
        self.cal_scores_by_class_ = {}
        for c in np.unique(cond_labels):
            self.cal_scores_by_class_[int(c)] = np.sort(nc_cal[cond_labels == c])
        return self

    def score_pvalues(self, proba_test: np.ndarray) -> np.ndarray:
        """Compute finite-sample valid Mondrian conformal p-values for test samples."""
        yhat_test, nc_test = self._nonconformity(proba_test)
        pvals = np.ones(len(nc_test), dtype=np.float64)

        for c in np.unique(yhat_test):
            mask = yhat_test == c
            cal_c = self.cal_scores_by_class_.get(int(c), self.global_cal_scores_)
            if len(cal_c) == 0:
                pvals[mask] = 1.0
                continue
            idx = np.searchsorted(cal_c, nc_test[mask], side="left")
            n_ge = len(cal_c) - idx
            pvals[mask] = (1.0 + n_ge) / (len(cal_c) + 1.0)

        return pvals
