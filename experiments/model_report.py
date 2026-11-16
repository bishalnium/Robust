"""Model report: confusion matrices, per-family recall, multiclass check (honest P1 split)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, classification_report
from xgboost import XGBClassifier

from robust.data.cleaning import get_numeric_feature_columns
from robust.data.splits import split_p0_random, split_p1_time_block
from robust.models.classifiers import build_classifier

df = pd.read_parquet(ROOT / "data/processed/cicids2017_improved.parquet")
sub = df.sample(n=min(600_000, len(df)), random_state=7).sort_index().reset_index(drop=True)
cols = get_numeric_feature_columns(sub, drop_dst_port=False)
out = {}
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=160)
for ax, (name, fn) in zip(axes, [("P0 Random split", split_p0_random), ("P1 Time-block split (honest)", split_p1_time_block)]):
    sp = fn(sub, cols, seed=42)
    clf = build_classifier("xgb", seed=42, use_gpu=True)
    clf.fit(sp.X_train, sp.y_train)
    pred = clf.predict(sp.X_test)
    cm = confusion_matrix(sp.y_test, pred)
    p, r, f, _ = precision_recall_fscore_support(sp.y_test, pred, average="binary")
    tn, fp, fn_, tp = cm.ravel()
    fams = {}
    for fam in np.unique(sp.fam_test):
        m = sp.fam_test == fam
        if fam != "BENIGN":
            fams[str(fam)] = {"n": int(m.sum()), "recall": round(float((pred[m] == 1).mean()), 4)}
    out[name] = {"confusion": cm.tolist(), "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
                 "accuracy": round(float((pred == sp.y_test).mean()), 4),
                 "fpr": round(fp / (fp + tn), 5), "fnr": round(fn_ / (fn_ + tp), 5), "per_family_recall": fams}
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="black", fontsize=11)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred BENIGN", "Pred ATTACK"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["True BENIGN", "True ATTACK"])
    ax.set_title(name)
fig.tight_layout()
(ROOT / "results/figures").mkdir(parents=True, exist_ok=True)
fig.savefig(ROOT / "results/figures/model_confusion_matrices.png")
(ROOT / "results/metrics/model_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
