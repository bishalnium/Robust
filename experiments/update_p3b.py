"""Fast helper to update P3b Target-Manifold Recalibration metrics and figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from experiments.run_benchmarks_and_seed_db import (
    generate_figures,
    prepare_improved_2017_parquet,
    prepare_improved_2018_sample_parquet,
)
from robust.data.cleaning import get_numeric_feature_columns
from robust.data.splits import split_p3_cross_dataset
from robust.eval.triage_metrics import evaluate_all_triage_methods, paired_wilcoxon_holm
from robust.models.classifiers import build_classifier
from robust.triage.policies import DECTTriageEngine


def main() -> None:
    out_path = ROOT_DIR / "results/metrics/full_benchmark_results.json"
    data = json.loads(out_path.read_text(encoding="utf-8"))

    df_imp, _ = prepare_improved_2017_parquet()
    df_2018, _ = prepare_improved_2018_sample_parquet()
    feat_cols = get_numeric_feature_columns(df_imp, drop_dst_port=False)
    work_df = (
        df_imp.sample(n=min(360_000, len(df_imp)), random_state=100)
        .sort_index()
        .reset_index(drop=True)
    )

    data["protocol_runs"]["P3b_CrossDataset_Recal500"] = []
    data["protocol_runs"]["P3b_CrossDataset_Recal2000"] = []

    for seed in [42, 43, 44]:
        sp_p3_zero = split_p3_cross_dataset(
            work_df, df_2018, feat_cols, recal_target_samples=0, seed=seed
        )
        clf_p3 = build_classifier("xgb", seed=seed, use_gpu=True)
        clf_p3.fit(sp_p3_zero.X_train, sp_p3_zero.y_train)
        for recal_n, p3_key in [
            (500, "P3b_CrossDataset_Recal500"),
            (2000, "P3b_CrossDataset_Recal2000"),
        ]:
            sp_p3 = split_p3_cross_dataset(
                work_df, df_2018, feat_cols, recal_target_samples=recal_n, seed=seed
            )
            prob_cal = clf_p3.predict_proba(sp_p3.X_cal)
            prob_te = clf_p3.predict_proba(sp_p3.X_test)
            mid = len(sp_p3.X_cal) // 2
            X_ref, y_ref = sp_p3.X_cal[:mid], sp_p3.y_cal[:mid]
            X_cal_eff, y_cal_eff, prob_cal_eff = (
                sp_p3.X_cal[mid:],
                sp_p3.y_cal[mid:],
                prob_cal[mid:],
            )
            engine = DECTTriageEngine(k_neighbors=10, max_ref_per_class=30_000, seed=seed)
            engine.fit(X_ref, y_ref, X_cal_eff, y_cal_eff, prob_cal_eff)
            t_scores = engine.score_all(sp_p3.X_test, prob_te)
            res_p3 = evaluate_all_triage_methods(
                y_true=sp_p3.y_test,
                yhat=t_scores.yhat,
                prob_attack=t_scores.prob_attack,
                method_scores=t_scores.method_scores,
                fam_test=sp_p3.fam_test,
            )
            res_p3["d6_unconstrained_defer_rate"] = t_scores.d6_unconstrained_defer_rate
            res_p3["seed"] = seed
            data["protocol_runs"][p3_key].append(res_p3)
            c5 = res_p3["methods"]["D5_MondrianConformal_ClfOnly"]["by_budget"]["B_5pct"]["error_recall"] * 100
            d5 = res_p3["methods"]["D8_DECT_Geometric"]["by_budget"]["B_5pct"]["error_recall"] * 100
            c10 = res_p3["methods"]["D5_MondrianConformal_ClfOnly"]["by_budget"]["B_10pct"]["error_recall"] * 100
            d10 = res_p3["methods"]["D8_DECT_Geometric"]["by_budget"]["B_10pct"]["error_recall"] * 100
            print(
                f"[Seed {seed}] {p3_key}: ClfOnly@5%={c5:.1f}% -> DECT@5%={d5:.1f}%, "
                f"ClfOnly@10%={c10:.1f}% -> DECT@10%={d10:.1f}%"
            )

    shift_keys = [
        k for k in data["protocol_runs"].keys() if k.startswith("P2_LOAFO_") or k.startswith("P3")
    ]
    dect_5pct = [
        r["methods"]["D8_DECT_Geometric"]["by_budget"]["B_5pct"]["error_recall"]
        for k in shift_keys
        for r in data["protocol_runs"][k]
    ]
    baselines_5pct = {
        b_key: [
            r["methods"][b_key]["by_budget"]["B_5pct"]["error_recall"]
            for k in shift_keys
            for r in data["protocol_runs"][k]
        ]
        for b_key in [
            "D1_Random",
            "D2_MSP",
            "D3_Entropy",
            "D5_MondrianConformal_ClfOnly",
            "D6_DualThresholdConformal",
            "D7_ConformalNovelty_Only",
        ]
    }
    data["wilcoxon_holm_p2_at_5pct"] = paired_wilcoxon_holm(dect_5pct, baselines_5pct)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    generate_figures(data)
    print("Wilcoxon stats:", json.dumps(data["wilcoxon_holm_p2_at_5pct"], indent=2))


if __name__ == "__main__":
    main()
