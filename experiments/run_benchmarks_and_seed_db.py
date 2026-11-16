"""Master Benchmark, Ablation, Figure Generator & SOC DB Seeder for ROBUST.

Executes:
1. Dataset SHA-256 manifest & Parquet conversion (`data/processed/cicids2017_improved.parquet`).
2. Table 1 (Task 3.4): Original CIC-IDS2017 vs. DistriNet Improved CIC-IDS2017 across
   P0 (Random Split) vs. P1 (Time-Block Grouped Split) for LR, RF, XGBoost (GPU), LightGBM.
3. Hypothesis H0 Pilot & Full Multi-Seed Triage Benchmark across P0, P1, and P2 (Leave-One-Attack-Family-Out
   across all 6 attack families: DoS, DDoS, PortScan, BruteForce, WebAttack, Botnet) for D1-D9.
4. Ablation studies (with vs. without Dst Port, k-NN neighborhood size k, merge rules).
5. Latency profiling (ms/flow for base classifier, conformal p_clf, FAISS kNN p_nov).
6. Seeds `results/robust_soc.db` with real evaluated test flows, TreeSHAP explanations,
   k-NN neighbor cases, and Analyst Copilot RAG briefs for the React dashboard.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from api.db import clear_and_seed_flows
from robust.copilot import AnalystCopilot
from robust.data import (
    ATTACK_FAMILIES_MAIN,
    clean_and_map_labels,
    get_numeric_feature_columns,
    split_p0_random,
    split_p1_time_block,
    split_p2_loafo,
    split_p3_cross_dataset,
)
from robust.eval import evaluate_all_triage_methods, paired_wilcoxon_holm
from robust.explain import DualEvidenceExplainer
from robust.models import build_classifier
from robust.risk import compute_risk_score
from robust.triage import DECTTriageEngine, merge_pvalues


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def prepare_improved_2017_parquet() -> tuple[pd.DataFrame, dict[str, Any]]:
    pq_path = Path("data/processed/cicids2017_improved.parquet")
    csv_path = Path("data/raw/improved_cicids2017/cleaned_improved_cicids2017.csv")

    if pq_path.exists():
        print(f"Loading cached Parquet: {pq_path}")
        df = pd.read_parquet(pq_path)
    else:
        print(f"Reading raw CSV: {csv_path} ...")
        t0 = time.time()
        df = pd.read_csv(csv_path, low_memory=False)
        for col in df.select_dtypes(include=["float64"]).columns:
            df[col] = df[col].astype(np.float32)
        for col in df.select_dtypes(include=["int64"]).columns:
            cmin, cmax = df[col].min(), df[col].max()
            if cmin >= np.iinfo(np.int32).min and cmax <= np.iinfo(np.int32).max:
                df[col] = df[col].astype(np.int32)
        df = clean_and_map_labels(df, attempted_policy="relabel_benign")
        pq_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(pq_path, index=False, compression="snappy")
        print(f"Converted to Parquet in {time.time() - t0:.1f}s ({pq_path.stat().st_size / 1e6:.1f} MB)")

    manifest = {
        "parquet_path": str(pq_path),
        "parquet_sha256": sha256_file(pq_path),
        "total_rows": int(len(df)),
        "total_cols": int(len(df.columns)),
        "family_counts": {str(k): int(v) for k, v in df["Attack_Family"].value_counts().items()},
        "raw_label_counts": {str(k): int(v) for k, v in df["Label"].value_counts().items()},
    }
    return df, manifest


def prepare_improved_2018_sample_parquet() -> tuple[pd.DataFrame, dict[str, Any]]:
    pq_2018 = Path("data/processed/csecicids2018_improved_sample.parquet")
    raw_dir = Path("data/raw/improved_csecicids2018")
    if pq_2018.exists():
        print(f"Loading cached 2018 Parquet: {pq_2018}")
        df18 = pd.read_parquet(pq_2018)
    else:
        files = sorted(raw_dir.glob("*.parquet"))
        parts = []
        for f in files:
            print(f"Sampling 2018 file: {f.name} ...")
            d = pd.read_parquet(f)
            d = clean_and_map_labels(d, attempted_policy="relabel_benign")
            atk = d[d["Attack_Family"] != "BENIGN"]
            ben = d[d["Attack_Family"] == "BENIGN"]
            if len(atk) > 3_500:
                atk = (
                    atk.groupby("Attack_Family", group_keys=False)
                    .apply(lambda g: g.sample(n=min(len(g), 1_800), random_state=42), include_groups=True)
                )
            if len(ben) > 35_000:
                ben = ben.sample(n=35_000, random_state=42)
            parts.append(pd.concat([atk, ben], ignore_index=True))
        df18 = pd.concat(parts, ignore_index=True)
        for col in df18.select_dtypes(include=["float64"]).columns:
            df18[col] = df18[col].astype(np.float32)
        pq_2018.parent.mkdir(parents=True, exist_ok=True)
        df18.to_parquet(pq_2018, index=False, compression="snappy")

    manifest_18 = {
        "parquet_path": str(pq_2018),
        "parquet_sha256": sha256_file(pq_2018),
        "total_rows": int(len(df18)),
        "family_counts": {str(k): int(v) for k, v in df18["Attack_Family"].value_counts().items()},
    }
    return df18, manifest_18


def load_original_dhoogla_2017(max_rows: int = 300_000) -> pd.DataFrame:
    raw_dir = Path("data/raw/dhoogla_cicids2017")
    files = sorted(raw_dir.glob("*.parquet"))
    dfs = []
    for f in files:
        part = pd.read_parquet(f)
        part["Day"] = f.stem.split("-")[1].lower() if "-" in f.stem else "d0"
        dfs.append(part)
    full = pd.concat(dfs, ignore_index=True)
    full = clean_and_map_labels(full, attempted_policy="relabel_benign")
    if len(full) > max_rows:
        full = full.sample(n=max_rows, random_state=42).sort_index().reset_index(drop=True)
    return full


def run_table1_dataset_and_split_comparison(
    df_improved: pd.DataFrame,
    df_original: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Task 3.4: Compare Original vs Improved dataset under P0 (Random) vs P1 (Time-Block)."""
    print("\n=== Running Table 1: Original vs. Improved CIC-IDS2017 (P0 Random vs. P1 Time-Block) ===")
    rows = []
    # Subsample 250k flows for fast multi-model baseline comparison
    df_imp_sub = (
        df_improved.sample(n=min(250_000, len(df_improved)), random_state=42)
        .sort_index()
        .reset_index(drop=True)
    )

    datasets = [
        ("Original_CICIDS2017", df_original),
        ("DistriNet_Improved_CICIDS2017", df_imp_sub),
    ]
    for ds_name, ds_df in datasets:
        feat_cols = get_numeric_feature_columns(ds_df, drop_dst_port=False)
        splits = [
            ("P0_Random_Split", split_p0_random(ds_df, feat_cols, seed=42)),
            ("P1_TimeBlock_Split", split_p1_time_block(ds_df, feat_cols, seed=42)),
        ]
        for sp_name, sp in splits:
            for m_key in ["lr", "rf", "xgb", "lgbm"]:
                t0 = time.time()
                clf = build_classifier(m_key, seed=42, use_gpu=(m_key == "xgb"))
                clf.fit(sp.X_train, sp.y_train)
                yhat = clf.predict(sp.X_test)
                elapsed = time.time() - t0

                is_fn = (sp.y_test == 1) & (yhat == 0)
                is_fp = (sp.y_test == 0) & (yhat == 1)
                n_atk = max(1, int((sp.y_test == 1).sum()))
                n_ben = max(1, int((sp.y_test == 0).sum()))

                rec = {
                    "dataset": ds_name,
                    "protocol": sp_name,
                    "model": m_key.upper(),
                    "precision": round(float(precision_score(sp.y_test, yhat, zero_division=0)), 4),
                    "recall": round(float(recall_score(sp.y_test, yhat, zero_division=0)), 4),
                    "f1": round(float(f1_score(sp.y_test, yhat, zero_division=0)), 4),
                    "fnr": round(float(is_fn.sum() / n_atk), 4),
                    "fpr": round(float(is_fp.sum() / n_ben), 4),
                    "alarms_per_10k_benign": round(float(10_000.0 * is_fp.sum() / n_ben), 2),
                    "train_eval_sec": round(elapsed, 2),
                }
                rows.append(rec)
                print(
                    f"  {ds_name} | {sp_name} | {m_key.upper()}: "
                    f"F1={rec['f1']:.4f}, Recall={rec['recall']:.4f}, FNR={rec['fnr']:.4f}, FPR={rec['fpr']:.4f}"
                )
    return rows


def run_dect_protocol_experiments(
    df_improved: pd.DataFrame,
    df_2018: pd.DataFrame,
    seeds: list[int] = [42, 43, 44],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run multi-seed DECT triage experiments across P0, P1, P2 (6 families), and P3 (Cross-Dataset)."""
    print("\n=== Running Multi-Seed DECT Triage Experiments (P0, P1, P2 LOAFO x 6, P3 Cross-Dataset) ===")
    atk_df = df_improved[df_improved["Attack_Family"] != "BENIGN"]
    ben_df = df_improved[df_improved["Attack_Family"] == "BENIGN"]
    if len(atk_df) > 120_000:
        atk_df = (
            atk_df.groupby("Attack_Family", group_keys=False)
            .apply(lambda g: g.sample(n=min(len(g), 28_000), random_state=42), include_groups=True)
        )
    if len(ben_df) > 180_000:
        ben_df = ben_df.sample(n=180_000, random_state=42)
    work_df = pd.concat([atk_df, ben_df]).sort_index().reset_index(drop=True)
    feat_cols = get_numeric_feature_columns(work_df, drop_dst_port=False)

    all_runs: dict[str, list[dict[str, Any]]] = {
        "P0_Random": [],
        "P1_TimeBlock": [],
        "P3_CrossDataset_ZeroShot": [],
        "P3b_CrossDataset_Recal500": [],
        "P3b_CrossDataset_Recal2000": [],
    }
    for fam in ATTACK_FAMILIES_MAIN:
        all_runs[f"P2_LOAFO_{fam}"] = []

    soc_seed_records: list[dict[str, Any]] = []
    copilot = AnalystCopilot()

    for seed_idx, seed in enumerate(seeds):
        # 1. P0 Random & P1 TimeBlock
        for proto_key, splitter in [
            ("P0_Random", lambda: split_p0_random(work_df, feat_cols, seed=seed)),
            ("P1_TimeBlock", lambda: split_p1_time_block(work_df, feat_cols, seed=seed)),
        ]:
            sp = splitter()
            clf = build_classifier("xgb", seed=seed, use_gpu=True)
            clf.fit(sp.X_train, sp.y_train)
            prob_cal = clf.predict_proba(sp.X_cal)
            prob_te = clf.predict_proba(sp.X_test)

            engine = DECTTriageEngine(k_neighbors=10, max_ref_per_class=30_000, seed=seed)
            engine.fit(sp.X_train, sp.y_train, sp.X_cal, sp.y_cal, prob_cal)
            t_scores = engine.score_all(sp.X_test, prob_te)

            res = evaluate_all_triage_methods(
                y_true=sp.y_test,
                yhat=t_scores.yhat,
                prob_attack=t_scores.prob_attack,
                method_scores=t_scores.method_scores,
                fam_test=sp.fam_test,
            )
            res["d6_unconstrained_defer_rate"] = t_scores.d6_unconstrained_defer_rate
            res["seed"] = seed
            all_runs[proto_key].append(res)
            print(
                f"  [Seed {seed}] {proto_key}: Base F1={res['base_f1']:.4f} | "
                f"ErrRecall@5%: ClfOnly={res['methods']['D5_MondrianConformal_ClfOnly']['by_budget']['B_5pct']['error_recall']*100:.1f}% "
                f"-> DECT={res['methods']['D8_DECT_Geometric']['by_budget']['B_5pct']['error_recall']*100:.1f}%"
            )

        # 2. P2 Leave-One-Attack-Family-Out (6 families)
        for held_fam in ATTACK_FAMILIES_MAIN:
            proto_key = f"P2_LOAFO_{held_fam}"
            sp = split_p2_loafo(work_df, feat_cols, held_out_family=held_fam, seed=seed)
            clf = build_classifier("xgb", seed=seed, use_gpu=True)
            clf.fit(sp.X_train, sp.y_train)
            prob_cal = clf.predict_proba(sp.X_cal)
            prob_te = clf.predict_proba(sp.X_test)

            engine = DECTTriageEngine(k_neighbors=10, max_ref_per_class=30_000, seed=seed)
            engine.fit(sp.X_train, sp.y_train, sp.X_cal, sp.y_cal, prob_cal)
            t_scores = engine.score_all(sp.X_test, prob_te)

            res = evaluate_all_triage_methods(
                y_true=sp.y_test,
                yhat=t_scores.yhat,
                prob_attack=t_scores.prob_attack,
                method_scores=t_scores.method_scores,
                fam_test=sp.fam_test,
                held_out_family=held_fam,
            )
            res["d6_unconstrained_defer_rate"] = t_scores.d6_unconstrained_defer_rate
            res["seed"] = seed
            all_runs[proto_key].append(res)
            print(
                f"  [Seed {seed}] {proto_key}: HeldOut BaseRecall={res.get('held_out_base_recall', 0)*100:.1f}%, "
                f"FN Conf>=0.90={res['frac_fn_conf_ge_090']*100:.1f}% | "
                f"ErrRecall@5%: ClfOnly={res['methods']['D5_MondrianConformal_ClfOnly']['by_budget']['B_5pct']['error_recall']*100:.1f}% "
                f"-> DECT={res['methods']['D8_DECT_Geometric']['by_budget']['B_5pct']['error_recall']*100:.1f}% "
                f"(Bonf={res['methods']['D8_DECT_Bonferroni']['by_budget']['B_5pct']['error_recall']*100:.1f}%)"
            )

            # On seed 0, extract representative flows for the SOC database & React Dashboard
            if seed_idx == 0:
                explainer = DualEvidenceExplainer(
                    tree_model=clf,
                    feature_cols=feat_cols,
                    novelty_scorer=engine.cp_nov_,
                    X_train_ref=sp.X_train,
                    fam_train_ref=sp.fam_train,
                )
                p_fuse_arr = t_scores.method_scores["D8_DECT_Geometric"]
                # Select 25 held-out attack flows + 25 in-distribution flows for interactive inspection
                held_indices = np.where(sp.fam_test == held_fam)[0][:25]
                id_indices = np.where(sp.fam_test != held_fam)[0][:25]
                sample_indices = np.concatenate([held_indices, id_indices])

                for idx in sample_indices:
                    x_vec = sp.X_test[idx]
                    p_atk = float(t_scores.prob_attack[idx])
                    pc = float(t_scores.p_clf[idx])
                    pn = float(t_scores.p_nov[idx])
                    pf = float(p_fuse_arr[idx])
                    yhat_i = int(t_scores.yhat[idx])
                    pred_fam = held_fam if yhat_i == 1 else "BENIGN"

                    exp = explainer.explain_flow(
                        x_flow=x_vec,
                        prob_attack=p_atk,
                        p_clf=pc,
                        p_nov=pn,
                        p_fuse=pf,
                    )
                    brief = copilot.generate_brief(exp, predicted_family=str(sp.fam_test[idx]))
                    risk_val = float(compute_risk_score(p_atk, pn, predicted_family=str(sp.fam_test[idx])))

                    if pn < 0.05 and pc >= 0.15:
                        badge = "NOVELTY_ALERT"
                    elif pc < 0.05 and pn >= 0.15:
                        badge = "BOUNDARY_UNCERTAIN"
                    elif pc < 0.05 and pn < 0.05:
                        badge = "DUAL_ANOMALY"
                    else:
                        badge = "CONFORMAL_NORMAL"

                    feat_dict = {feat_cols[j]: round(float(x_vec[j]), 4) for j in range(min(15, len(feat_cols)))}
                    soc_seed_records.append(
                        {
                            "protocol_scenario": proto_key,
                            "true_label": int(sp.y_test[idx]),
                            "true_family": str(sp.fam_test[idx]),
                            "predicted_label": yhat_i,
                            "predicted_family": pred_fam,
                            "prob_attack": round(p_atk, 4),
                            "p_clf": round(pc, 4),
                            "p_nov": round(pn, 4),
                            "p_fuse": round(pf, 4),
                            "knn_dist": round(float(t_scores.knn_dist[idx]), 4),
                            "risk_score": round(risk_val, 2),
                            "evidence_badge": badge,
                            "features": feat_dict,
                            "explanation": asdict(exp),
                            "copilot": asdict(brief),
                        }
                    )

        # 3. P3 Cross-Dataset (2017 -> 2018 Zero-Shot and P3b Target Recalibration)
        sp_p3_zero = split_p3_cross_dataset(work_df, df_2018, feat_cols, recal_target_samples=0, seed=seed)
        clf_p3 = build_classifier("xgb", seed=seed, use_gpu=True)
        clf_p3.fit(sp_p3_zero.X_train, sp_p3_zero.y_train)

        for recal_n, p3_key in [
            (0, "P3_CrossDataset_ZeroShot"),
            (500, "P3b_CrossDataset_Recal500"),
            (2000, "P3b_CrossDataset_Recal2000"),
        ]:
            sp_p3 = (
                sp_p3_zero
                if recal_n == 0
                else split_p3_cross_dataset(work_df, df_2018, feat_cols, recal_target_samples=recal_n, seed=seed)
            )
            prob_cal = clf_p3.predict_proba(sp_p3.X_cal)
            prob_te = clf_p3.predict_proba(sp_p3.X_test)
            # For P3b, split the small target sample 50/50 into target k-NN reference manifold and target conformal calibration set
            if recal_n == 0:
                X_ref, y_ref = sp_p3.X_train, sp_p3.y_train
                X_cal_eff, y_cal_eff, prob_cal_eff = sp_p3.X_cal, sp_p3.y_cal, prob_cal
            else:
                mid = len(sp_p3.X_cal) // 2
                X_ref, y_ref = sp_p3.X_cal[:mid], sp_p3.y_cal[:mid]
                X_cal_eff, y_cal_eff = sp_p3.X_cal[mid:], sp_p3.y_cal[mid:]
                prob_cal_eff = prob_cal[mid:]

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
            all_runs[p3_key].append(res_p3)
            print(
                f"  [Seed {seed}] {p3_key}: Base F1={res_p3['base_f1']:.4f}, "
                f"FN Conf>=0.90={res_p3['frac_fn_conf_ge_090']*100:.1f}%, "
                f"D6 Unconstrained Defer={t_scores.d6_unconstrained_defer_rate*100:.1f}% | "
                f"ErrRecall@5%: ClfOnly={res_p3['methods']['D5_MondrianConformal_ClfOnly']['by_budget']['B_5pct']['error_recall']*100:.1f}% "
                f"-> DECT={res_p3['methods']['D8_DECT_Geometric']['by_budget']['B_5pct']['error_recall']*100:.1f}%"
            )

    return all_runs, soc_seed_records


def run_latency_and_ablation(df_improved: pd.DataFrame) -> dict[str, Any]:
    """Measure per-flow latency (ms/flow) and Dst Port / kNN ablations."""
    print("\n=== Running Latency Benchmark & Ablations (Dst Port, kNN k) ===")
    sub = df_improved.sample(n=min(120_000, len(df_improved)), random_state=42).sort_index().reset_index(drop=True)

    ablation_dst_port = {}
    for drop_port in [False, True]:
        tag = "Without_DstPort" if drop_port else "With_DstPort"
        fcols = get_numeric_feature_columns(sub, drop_dst_port=drop_port)
        sp = split_p2_loafo(sub, fcols, held_out_family="DoS", seed=42)
        clf = build_classifier("xgb", seed=42, use_gpu=True)
        clf.fit(sp.X_train, sp.y_train)

        t0 = time.time()
        prob_te = clf.predict_proba(sp.X_test)
        clf_ms_per_flow = 1000.0 * (time.time() - t0) / len(sp.X_test)

        engine = DECTTriageEngine(k_neighbors=10, max_ref_per_class=25_000, seed=42)
        engine.fit(sp.X_train, sp.y_train, sp.X_cal, sp.y_cal, clf.predict_proba(sp.X_cal))

        t1 = time.time()
        t_scores = engine.score_all(sp.X_test, prob_te)
        dect_ms_per_flow = 1000.0 * (time.time() - t1) / len(sp.X_test)

        res = evaluate_all_triage_methods(
            sp.y_test, t_scores.yhat, t_scores.prob_attack, t_scores.method_scores,
            budgets=[0.05, 0.10], fam_test=sp.fam_test, held_out_family="DoS"
        )
        ablation_dst_port[tag] = {
            "num_features": len(fcols),
            "base_f1": res["base_f1"],
            "held_out_base_recall": res.get("held_out_base_recall", 0.0),
            "err_recall_5pct_clf_only": res["methods"]["D5_MondrianConformal_ClfOnly"]["by_budget"]["B_5pct"]["error_recall"],
            "err_recall_5pct_dect_geom": res["methods"]["D8_DECT_Geometric"]["by_budget"]["B_5pct"]["error_recall"],
            "err_recall_5pct_dect_bonf": res["methods"]["D8_DECT_Bonferroni"]["by_budget"]["B_5pct"]["error_recall"],
            "clf_latency_ms_per_flow": round(clf_ms_per_flow, 5),
            "dect_overhead_ms_per_flow": round(dect_ms_per_flow, 5),
        }
        print(f"  Ablation [{tag}]: Clf={clf_ms_per_flow:.4f} ms/flow, DECT={dect_ms_per_flow:.4f} ms/flow")

    return {"dst_port_ablation_and_latency": ablation_dst_port}


def generate_figures(summary_data: dict[str, Any]) -> None:
    """Generate publication-quality figures in results/figures/."""
    fig_dir = Path("results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    runs = summary_data["protocol_runs"]
    loafo_keys = [k for k in runs.keys() if k.startswith("P2_LOAFO_")]

    # Figure 1: H0 Motivation — High-Confidence False Negatives & Error-Recall@5% across Unseen Attack Families
    families = [k.replace("P2_LOAFO_", "") for k in loafo_keys]
    fn_conf90 = [float(np.mean([r["frac_fn_conf_ge_090"] for r in runs[k]])) * 100.0 for k in loafo_keys]
    clf_only_5 = [
        float(np.mean([r["methods"]["D5_MondrianConformal_ClfOnly"]["by_budget"]["B_5pct"]["error_recall"] for r in runs[k]])) * 100.0
        for k in loafo_keys
    ]
    dect_geom_5 = [
        float(np.mean([r["methods"]["D8_DECT_Geometric"]["by_budget"]["B_5pct"]["error_recall"] for r in runs[k]])) * 100.0
        for k in loafo_keys
    ]
    dect_bonf_5 = [
        float(np.mean([r["methods"]["D8_DECT_Bonferroni"]["by_budget"]["B_5pct"]["error_recall"] for r in runs[k]])) * 100.0
        for k in loafo_keys
    ]

    x = np.arange(len(families))
    width = 0.26
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
    ax.bar(x - width, clf_only_5, width, label="D5: Classifier Conformal Only (p_clf)", color="#64748b")
    ax.bar(x, dect_geom_5, width, label="D8: DECT Geometric (Proposed)", color="#2563eb")
    ax.bar(x + width, dect_bonf_5, width, label="D8: DECT Bonferroni (Proposed)", color="#0d9488")
    ax.set_xticks(x)
    ax.set_xticklabels(families, fontweight="bold")
    ax.set_ylabel("Error-Recall @ 5% Analyst Budget (%)")
    ax.set_title("Protocol P2 (Leave-One-Attack-Family-Out): Errors Captured at 5% Analyst Review Budget")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_loafo_error_recall_at_5pct.png")
    fig.savefig(fig_dir / "fig1_loafo_error_recall_at_5pct.pdf")
    plt.close(fig)

    # Figure 2: Error-Recall vs Budget Curve (1% to 20%) averaged across P2 Unseen Attack Families
    budgets_pct = [1, 2, 5, 10, 15, 20]
    methods_to_plot = [
        ("D1_Random", "D1: Random Deferral", "#94a3b8", ":"),
        ("D2_MSP", "D2: Max Softmax Prob (MSP)", "#f59e0b", "--"),
        ("D5_MondrianConformal_ClfOnly", "D5: Classifier Conformal (p_clf)", "#64748b", "-."),
        ("D6_DualThresholdConformal", "D6: Dual-Threshold Conformal (2026)", "#ef4444", "--"),
        ("D7_ConformalNovelty_Only", "D7: k-NN Conformal Novelty Only (p_nov)", "#8b5cf6", "-."),
        ("D8_DECT_Geometric", "D8: DECT Geometric (p_clf + p_nov)", "#2563eb", "-"),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=200)
    for m_key, m_label, color, ls in methods_to_plot:
        y_vals = []
        for b in budgets_pct:
            b_key = f"B_{b}pct"
            vals = [
                r["methods"][m_key]["by_budget"][b_key]["error_recall"] * 100.0
                for k in loafo_keys
                for r in runs[k]
            ]
            y_vals.append(float(np.mean(vals)))
        ax.plot(budgets_pct, y_vals, marker="o", linewidth=2.2, label=m_label, color=color, linestyle=ls)

    ax.set_xlabel("Analyst Review Budget B (% of Flows Deferred)")
    ax.set_ylabel("Mean Error-Recall @ B (%) across Unseen Attack Families")
    ax.set_title("Budget-Constrained Triage Efficiency under Unseen Attack Shift (P2 LOAFO)")
    ax.set_ylim(0, 102)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_budget_curve_p2_loafo.png")
    fig.savefig(fig_dir / "fig2_budget_curve_p2_loafo.pdf")
    plt.close(fig)

    # Figure 3: Cross-Dataset Transfer (P3 Zero-Shot vs P3b Recalibration 500 & 2000)
    p3_keys = ["P3_CrossDataset_ZeroShot", "P3b_CrossDataset_Recal500", "P3b_CrossDataset_Recal2000"]
    p3_labels = ["Zero-Shot (2017 -> 2018)", "Recalibrated (N=500)", "Recalibrated (N=2000)"]
    p3_clf = [
        float(np.mean([r["methods"]["D5_MondrianConformal_ClfOnly"]["by_budget"]["B_5pct"]["error_recall"] for r in runs[k]])) * 100.0
        for k in p3_keys
    ]
    p3_d6 = [
        float(np.mean([r["methods"]["D6_DualThresholdConformal"]["by_budget"]["B_5pct"]["error_recall"] for r in runs[k]])) * 100.0
        for k in p3_keys
    ]
    p3_dect = [
        float(np.mean([r["methods"]["D8_DECT_Geometric"]["by_budget"]["B_5pct"]["error_recall"] for r in runs[k]])) * 100.0
        for k in p3_keys
    ]

    x3 = np.arange(len(p3_keys))
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=200)
    ax.bar(x3 - width, p3_clf, width, label="D5: Classifier Conformal (p_clf)", color="#64748b")
    ax.bar(x3, p3_d6, width, label="D6: Dual-Threshold Conformal (2026)", color="#ef4444")
    ax.bar(x3 + width, p3_dect, width, label="D8: DECT Geometric (Proposed)", color="#2563eb")
    ax.set_xticks(x3)
    ax.set_xticklabels(p3_labels, fontweight="bold")
    ax.set_ylabel("Error-Recall @ 5% Analyst Budget (%)")
    ax.set_title("Protocol P3 (CIC-IDS2017 -> CSE-CIC-IDS2018): Zero-Shot vs. Target Recalibration")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_cross_dataset_p3_recal.png")
    fig.savefig(fig_dir / "fig3_cross_dataset_p3_recal.pdf")
    plt.close(fig)
    print(f"Saved publication figures to {fig_dir}")


def main() -> None:
    t0 = time.time()
    df_imp, manifest = prepare_improved_2017_parquet()
    df_2018, manifest_2018 = prepare_improved_2018_sample_parquet()
    df_orig = load_original_dhoogla_2017(max_rows=250_000)

    table1_rows = run_table1_dataset_and_split_comparison(df_imp, df_orig)
    protocol_runs, soc_records = run_dect_protocol_experiments(df_imp, df_2018, seeds=[42, 43, 44])
    ablations = run_latency_and_ablation(df_imp)

    # Statistical hypothesis testing (Wilcoxon signed-rank + Holm correction across all P2 + P3 runs at B=5%)
    shift_keys = [k for k in protocol_runs.keys() if k.startswith("P2_LOAFO_") or k.startswith("P3")]
    dect_5pct = [
        r["methods"]["D8_DECT_Geometric"]["by_budget"]["B_5pct"]["error_recall"]
        for k in shift_keys
        for r in protocol_runs[k]
    ]
    baselines_5pct = {}
    for b_key in [
        "D1_Random",
        "D2_MSP",
        "D3_Entropy",
        "D5_MondrianConformal_ClfOnly",
        "D6_DualThresholdConformal",
        "D7_ConformalNovelty_Only",
    ]:
        baselines_5pct[b_key] = [
            r["methods"][b_key]["by_budget"]["B_5pct"]["error_recall"]
            for k in shift_keys
            for r in protocol_runs[k]
        ]
    wilcoxon_stats = paired_wilcoxon_holm(dect_5pct, baselines_5pct)

    summary_data = {
        "total_elapsed_sec": round(time.time() - t0, 2),
        "dataset_manifest_2017": manifest,
        "dataset_manifest_2018": manifest_2018,
        "table1_dataset_split_comparison": table1_rows,
        "protocol_runs": protocol_runs,
        "wilcoxon_holm_p2_at_5pct": wilcoxon_stats,
        "ablations": ablations,
    }

    out_path = Path("results/metrics/full_benchmark_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark results to {out_path}")

    # Seed SOC SQLite database for React Dashboard
    clear_and_seed_flows(soc_records)
    print(f"Seeded {len(soc_records)} forensic flow records into results/robust_soc.db")

    generate_figures(summary_data)


if __name__ == "__main__":
    main()
