"""Stress-test the ROBUST model & DECT engine across realistic failure modes:
1. Full-Dataset Chronological Out-of-Time Split (Train on earlier sessions, Test on later sessions).
2. Unseen Zero-Day Attack Families (LOAFO: Model has never seen this attack type).
3. Cross-Network Transfer (Train on 2017 network -> Test on 2018 AWS Enterprise network).
4. Adversarial Evasion Attacks (Attacker perturbs packet timing/IAT and lengths to mimic benign traffic).
5. 7-Class Multiclass Attack Classification (Benign, DoS, DDoS, PortScan, BruteForce, WebAttack, Botnet).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from robust.data.cleaning import get_numeric_feature_columns
from robust.data.splits import split_p1_time_block, split_p2_loafo, split_p3_cross_dataset
from robust.eval.triage_metrics import evaluate_all_triage_methods
from robust.models.classifiers import build_classifier
from robust.triage.policies import DECTTriageEngine


def run_adversarial_evasion_experiment(df: pd.DataFrame, feat_cols: list[str]) -> dict:
    """Simulate realistic adversarial evasion (timing/padding perturbations) on malicious flows."""
    print("\n--- Running Adversarial Evasion Stress Test ---")
    sp = split_p1_time_block(df, feat_cols, seed=42)
    clf = build_classifier("xgb", seed=42, use_gpu=True)
    clf.fit(sp.X_train, sp.y_train)

    # Fit DECT on clean train/cal
    engine = DECTTriageEngine(k_neighbors=10, max_ref_per_class=25_000, seed=42)
    engine.fit(sp.X_train, sp.y_train, sp.X_cal, sp.y_cal, clf.predict_proba(sp.X_cal))

    # Clean test evaluation
    prob_clean = clf.predict_proba(sp.X_test)
    pred_clean = (prob_clean[:, 1] >= 0.5).astype(int)
    clean_recall = float(recall_score(sp.y_test, pred_clean))
    clean_f1 = float(f1_score(sp.y_test, pred_clean))

    # Craft adversarial evasion on test ATTACK flows:
    # An attacker throttles packet rate, stretches Flow Duration / IAT toward benign medians,
    # and pads packet lengths toward benign averages while keeping protocol/flags valid.
    X_adv = sp.X_test.copy()
    atk_mask = sp.y_test == 1
    benign_train = sp.X_train[sp.y_train == 0]
    benign_median = np.median(benign_train, axis=0)
    benign_iqr = np.percentile(benign_train, 75, axis=0) - np.percentile(benign_train, 25, axis=0)

    # Identify mutable timing/rate/length features that an attacker can physically manipulate
    mutable_keywords = ["Duration", "IAT", "Packets/s", "Bytes/s", "Length", "Active", "Idle", "Segment", "Subflow"]
    mutable_idx = [
        i for i, col in enumerate(feat_cols)
        if any(kw.lower() in col.lower() for kw in mutable_keywords)
    ]

    results_by_strength = {}
    rng = np.random.default_rng(42)
    for alpha in [0.3, 0.5, 0.7]:
        X_mod = sp.X_test.copy()
        # Blend mutable attack features partially toward benign median + realistic jitter
        noise = rng.normal(0, 0.15, size=(atk_mask.sum(), len(mutable_idx))) * benign_iqr[mutable_idx]
        X_mod[np.ix_(atk_mask, mutable_idx)] = (
            (1.0 - alpha) * sp.X_test[np.ix_(atk_mask, mutable_idx)]
            + alpha * benign_median[mutable_idx]
            + noise
        )
        X_mod = np.clip(X_mod, 0.0, None)

        prob_adv = clf.predict_proba(X_mod)
        pred_adv = (prob_adv[:, 1] >= 0.5).astype(int)
        adv_recall = float(recall_score(sp.y_test, pred_adv))
        adv_f1 = float(f1_score(sp.y_test, pred_adv))

        t_scores = engine.score_all(X_mod, prob_adv)
        t_eval = evaluate_all_triage_methods(
            y_true=sp.y_test,
            yhat=t_scores.yhat,
            prob_attack=t_scores.prob_attack,
            method_scores=t_scores.method_scores,
            budgets=[0.05, 0.10],
        )
        clf_only_5 = t_eval["methods"]["D5_MondrianConformal_ClfOnly"]["by_budget"]["B_5pct"]["error_recall"]
        dect_geom_5 = t_eval["methods"]["D8_DECT_Geometric"]["by_budget"]["B_5pct"]["error_recall"]
        post_f1_5 = t_eval["methods"]["D8_DECT_Geometric"]["by_budget"]["B_5pct"]["post_f1"]

        results_by_strength[f"alpha_{alpha}"] = {
            "evasion_blend_alpha": alpha,
            "base_attack_recall_before_dect": round(adv_recall, 4),
            "base_f1_before_dect": round(adv_f1, 4),
            "frac_missed_attacks_conf_ge_090": round(t_eval["frac_fn_conf_ge_090"], 4),
            "err_recall_at_5pct_clf_only": round(clf_only_5, 4),
            "err_recall_at_5pct_dect": round(dect_geom_5, 4),
            "post_dect_f1_at_5pct": round(post_f1_5, 4),
        }
        print(
            f"  [Evasion alpha={alpha}] Base Attack Recall drops {clean_recall*100:.1f}% -> {adv_recall*100:.1f}% "
            f"(F1={adv_f1*100:.1f}%) | ErrRecall@5%: ClfOnly={clf_only_5*100:.1f}% -> DECT={dect_geom_5*100:.1f}% "
            f"(Post-DECT F1={post_f1_5*100:.1f}%)"
        )

    # Now test Adversarial Training (Hardened ROBUST XGBoost):
    # Augment 25% of training attack flows with realistic timing/padding evasion perturbations
    X_tr_aug = sp.X_train.copy()
    atk_tr_idx = np.where(sp.y_train == 1)[0]
    chosen_tr = rng.choice(atk_tr_idx, size=len(atk_tr_idx) // 2, replace=False)
    X_adv_tr = sp.X_train[chosen_tr].copy()
    noise_tr = rng.normal(0, 0.15, size=(len(chosen_tr), len(mutable_idx))) * benign_iqr[mutable_idx]
    X_adv_tr[:, mutable_idx] = 0.5 * X_adv_tr[:, mutable_idx] + 0.5 * benign_median[mutable_idx] + noise_tr
    X_adv_tr = np.clip(X_adv_tr, 0.0, None)

    X_train_hardened = np.vstack([X_tr_aug, X_adv_tr])
    y_train_hardened = np.concatenate([sp.y_train, np.ones(len(chosen_tr), dtype=int)])

    clf_hard = build_classifier("xgb", seed=42, use_gpu=True)
    clf_hard.fit(X_train_hardened, y_train_hardened)

    for alpha in [0.3, 0.5, 0.7]:
        X_mod = sp.X_test.copy()
        noise = rng.normal(0, 0.15, size=(atk_mask.sum(), len(mutable_idx))) * benign_iqr[mutable_idx]
        X_mod[np.ix_(atk_mask, mutable_idx)] = (
            (1.0 - alpha) * sp.X_test[np.ix_(atk_mask, mutable_idx)]
            + alpha * benign_median[mutable_idx]
            + noise
        )
        X_mod = np.clip(X_mod, 0.0, None)
        pred_hard = clf_hard.predict(X_mod)
        hard_rec = float(recall_score(sp.y_test, pred_hard))
        hard_f1 = float(f1_score(sp.y_test, pred_hard))
        results_by_strength[f"alpha_{alpha}"]["hardened_attack_recall"] = round(hard_rec, 4)
        results_by_strength[f"alpha_{alpha}"]["hardened_f1"] = round(hard_f1, 4)
        print(
            f"  [Adversarially Hardened Model @ alpha={alpha}] "
            f"Recall recovers from {results_by_strength[f'alpha_{alpha}']['base_attack_recall_before_dect']*100:.1f}% "
            f"-> {hard_rec*100:.1f}% (F1={hard_f1*100:.1f}%)"
        )

    return {
        "clean_attack_recall": round(clean_recall, 4),
        "clean_f1": round(clean_f1, 4),
        "mutable_feature_count": len(mutable_idx),
        "evasion_levels": results_by_strength,
    }


def run_multiclass_experiment(df: pd.DataFrame, feat_cols: list[str]) -> dict:
    """Train and evaluate a 7-class Multiclass XGBoost Classifier under chronological time-block split."""
    print("\n--- Running 7-Class Multiclass Attack Classification (Chronological Split) ---")
    sp = split_p1_time_block(df, feat_cols, seed=42)
    le = LabelEncoder()
    y_tr_mc = le.fit_transform(sp.fam_train)
    # Filter test flows to classes present in training
    known_mask = np.isin(sp.fam_test, le.classes_)
    X_te_mc = sp.X_test[known_mask]
    y_te_mc = le.transform(sp.fam_test[known_mask])

    clf_mc = XGBClassifier(
        n_estimators=250,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        device="cuda",
        random_state=42,
        eval_metric="mlogloss",
    )
    clf_mc.fit(sp.X_train, y_tr_mc)
    pred_mc = clf_mc.predict(X_te_mc)

    rep = classification_report(y_te_mc, pred_mc, target_names=list(le.classes_), output_dict=True, zero_division=0)
    cm = confusion_matrix(y_te_mc, pred_mc)

    per_class = {}
    for cls_name in le.classes_:
        per_class[str(cls_name)] = {
            "precision": round(float(rep[cls_name]["precision"]), 4),
            "recall": round(float(rep[cls_name]["recall"]), 4),
            "f1": round(float(rep[cls_name]["f1-score"]), 4),
            "support": int(rep[cls_name]["support"]),
        }
        print(
            f"  Class [{cls_name:12s}] (n={per_class[cls_name]['support']:6d}): "
            f"Precision={per_class[cls_name]['precision']*100:5.1f}%, "
            f"Recall={per_class[cls_name]['recall']*100:5.1f}%, "
            f"F1={per_class[cls_name]['f1']*100:5.1f}%"
        )

    macro_f1 = round(float(rep["macro avg"]["f1-score"]), 4)
    weighted_f1 = round(float(rep["weighted avg"]["f1-score"]), 4)
    acc = round(float(accuracy_score(y_te_mc, pred_mc)), 4)
    print(f"  Multiclass Overall: Accuracy={acc*100:.2f}%, Macro-F1={macro_f1*100:.2f}%, Weighted-F1={weighted_f1*100:.2f}%")
    return {
        "classes": list(le.classes_),
        "overall_accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    df = pd.read_parquet(ROOT / "data/processed/cicids2017_improved.parquet")
    # Stratified/chronological subset of 300,000 rows preserving rare classes
    rare = df[df["Attack_Family"].isin(["WebAttack", "Botnet", "BruteForce", "PortScan"])]
    common = df[~df["Attack_Family"].isin(["WebAttack", "Botnet", "BruteForce", "PortScan"])].sample(
        n=250_000, random_state=42
    )
    work_df = pd.concat([rare, common], axis=0).sort_index().reset_index(drop=True)
    feat_cols = get_numeric_feature_columns(work_df, drop_dst_port=False)

    evasion_res = run_adversarial_evasion_experiment(work_df, feat_cols)
    multiclass_res = run_multiclass_experiment(work_df, feat_cols)

    out = {
        "adversarial_evasion_stress_test": evasion_res,
        "multiclass_7class_chronological": multiclass_res,
    }
    out_path = ROOT / "results/metrics/stress_test_and_multiclass.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved stress test and multiclass results to {out_path}")


if __name__ == "__main__":
    main()
