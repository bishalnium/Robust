"""Evidence B: Class-Conditional k-NN Novelty Conformal p-values using FAISS (Task 4.2).

Tests the hypothesis: "Does flow x look typical of training flows that genuinely
belong to the class y_hat that the classifier just assigned to x?"

When an unseen attack or cross-network flow is misclassified as BENIGN with 0.99
confidence, its distance to true BENIGN training flows remains large, producing a
small conformal novelty p-value `p_nov(x)`.
"""

from __future__ import annotations

import faiss
import numpy as np
from sklearn.preprocessing import RobustScaler


class ClassConditionalKNNNovelty:
    """FAISS-accelerated class-conditional k-NN conformal novelty scorer."""

    def __init__(
        self,
        k: int = 10,
        max_ref_per_class: int = 40_000,
        clip_val: float = 10.0,
        seed: int = 42,
    ) -> None:
        self.k = k
        self.max_ref_per_class = max_ref_per_class
        self.clip_val = clip_val
        self.seed = seed

        self.scaler_: RobustScaler | None = None
        self.indices_by_class_: dict[int, faiss.IndexFlatL2] = {}
        self.ref_orig_indices_by_class_: dict[int, np.ndarray] = {}
        self.cal_dists_by_class_: dict[int, np.ndarray] = {}
        self.global_cal_dists_: np.ndarray = np.array([], dtype=np.float64)

    def _preprocess(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        X_log = np.sign(X_clean) * np.log1p(np.abs(X_clean))
        if fit:
            self.scaler_ = RobustScaler()
            X_sc = self.scaler_.fit_transform(X_log)
        else:
            if self.scaler_ is None:
                raise RuntimeError("ClassConditionalKNNNovelty must be fitted before transform.")
            X_sc = self.scaler_.transform(X_log)
        return np.ascontiguousarray(np.clip(X_sc, -self.clip_val, self.clip_val), dtype=np.float32)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray,
        yhat_cal: np.ndarray,
    ) -> "ClassConditionalKNNNovelty":
        """Build per-class FAISS indices on X_train (fitted on T only) and calibrate on X_cal."""
        rng = np.random.default_rng(self.seed)
        X_tr_proc = self._preprocess(X_train, fit=True)
        X_cal_proc = self._preprocess(X_cal, fit=False)

        d = X_tr_proc.shape[1]
        self.indices_by_class_ = {}
        self.ref_orig_indices_by_class_ = {}

        for c in np.unique(y_train):
            c_int = int(c)
            c_idx = np.where(y_train == c)[0]
            if len(c_idx) > self.max_ref_per_class:
                c_idx = rng.choice(c_idx, size=self.max_ref_per_class, replace=False)
            self.ref_orig_indices_by_class_[c_int] = c_idx

            index = faiss.IndexFlatL2(d)
            index.add(X_tr_proc[c_idx])
            self.indices_by_class_[c_int] = index

        # Calibrate novelty distances per predicted class on C
        cal_dists = self._mean_knn_distance(X_cal_proc, yhat_cal)
        self.global_cal_dists_ = np.sort(cal_dists)
        self.cal_dists_by_class_ = {}
        for c in np.unique(yhat_cal):
            c_int = int(c)
            self.cal_dists_by_class_[c_int] = np.sort(cal_dists[yhat_cal == c])

        return self

    def _mean_knn_distance(self, X_proc: np.ndarray, target_classes: np.ndarray) -> np.ndarray:
        """Compute decision-targeted class-conditional k-NN nonconformity score.

        - For flows predicted BENIGN (y_hat = 0):
            s_0(x) = d_kNN(x, T_0)
          Measures distance from known benign training traffic (catches stealth False Negatives /
          unseen attacks that the classifier confidently mislabeled as benign).
        - For flows predicted ATTACK (y_hat = 1):
            s_1(x) = d_kNN(x, T_1) - d_kNN(x, T_0)
          Measures relative proximity to benign vs. attack training manifolds (catches False
          Positives while avoiding wasting analyst budget on novel attacks that the classifier
          ALREADY correctly flagged as malicious).
        """
        dists_out = np.zeros(len(X_proc), dtype=np.float64)
        idx_0 = self.indices_by_class_.get(0)
        idx_1 = self.indices_by_class_.get(1)

        mask_0 = target_classes == 0
        if np.any(mask_0) and idx_0 is not None and idx_0.ntotal > 0:
            k0 = min(self.k, idx_0.ntotal)
            sq0, _ = idx_0.search(X_proc[mask_0], k0)
            dists_out[mask_0] = np.sqrt(np.maximum(sq0, 0.0)).mean(axis=1)

        mask_1 = target_classes != 0
        if np.any(mask_1) and idx_1 is not None and idx_1.ntotal > 0:
            k1 = min(self.k, idx_1.ntotal)
            sq1, _ = idx_1.search(X_proc[mask_1], k1)
            d1 = np.sqrt(np.maximum(sq1, 0.0)).mean(axis=1)
            if idx_0 is not None and idx_0.ntotal > 0:
                k0 = min(self.k, idx_0.ntotal)
                sq0_for_1, _ = idx_0.search(X_proc[mask_1], k0)
                d0 = np.sqrt(np.maximum(sq0_for_1, 0.0)).mean(axis=1)
                dists_out[mask_1] = d1 - d0
            else:
                dists_out[mask_1] = d1

        return dists_out

    def score_pvalues(self, X_test: np.ndarray, yhat_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (p_nov, raw_mean_knn_dist) for each test sample."""
        X_te_proc = self._preprocess(X_test, fit=False)
        te_dists = self._mean_knn_distance(X_te_proc, yhat_test)
        p_nov = np.ones(len(X_test), dtype=np.float64)

        for c in np.unique(yhat_test):
            c_int = int(c)
            mask = yhat_test == c
            cal_c = self.cal_dists_by_class_.get(c_int, self.global_cal_dists_)
            if len(cal_c) == 0:
                p_nov[mask] = 1.0
                continue
            idx = np.searchsorted(cal_c, te_dists[mask], side="left")
            n_ge = len(cal_c) - idx
            p_nov[mask] = (1.0 + n_ge) / (len(cal_c) + 1.0)

        return p_nov, te_dists

    def query_nearest_neighbors(
        self, X_query: np.ndarray, target_class: int, top_m: int = 3
    ) -> tuple[np.ndarray, np.ndarray]:
        """Retrieve (original_train_indices, distances) of top_m nearest training flows for XAI."""
        X_q_proc = self._preprocess(np.atleast_2d(X_query), fit=False)
        index = self.indices_by_class_[int(target_class)]
        ref_map = self.ref_orig_indices_by_class_[int(target_class)]
        m_eff = min(top_m, index.ntotal)
        sq_dists, local_idx = index.search(X_q_proc, m_eff)
        return ref_map[local_idx], np.sqrt(np.maximum(sq_dists, 0.0))
