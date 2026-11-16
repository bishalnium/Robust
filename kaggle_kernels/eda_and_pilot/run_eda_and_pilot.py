"""Phase 2 Kaggle Kernel: Dataset Audit, Parquet Compression, and Go/No-Go Pilot (H0).

Attached Kaggle Datasets:
- ernie55ernie/improved-cicids2017-and-csecicids2018
- dhoogla/cicids2017
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler
import xgboost as xgb

INPUT_ROOT = Path("/kaggle/input")
OUT_DIR = Path("/kaggle/working")

# Identifiers to drop before ML modeling (strict leakage control)
DROP_IDENTIFIER_COLS = [
    "id",
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Timestamp",
    "Attempted Category",
]

# Attack family mapping for DistriNet Improved CIC-IDS2017 & CSE-CIC-IDS2018
FAMILY_MAP = {
    "BENIGN": "BENIGN",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "DDoS-LOIC-HTTP": "DDoS",
    "DDoS-LOIC-UDP": "DDoS",
    "DDoS-HOIC": "DDoS",
    "PortScan": "PortScan",
    "Portscan": "PortScan",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "FTP-BruteForce": "BruteForce",
    "SSH-BruteForce": "BruteForce",
    "Web Attack - Brute Force": "WebAttack",
    "Web Attack - XSS": "WebAttack",
    "Web Attack - Sql Injection": "WebAttack",
    "Brute Force -Web": "WebAttack",
    "Brute Force -XSS": "WebAttack",
    "SQL Injection": "WebAttack",
    "Bot": "Botnet",
    "Botnet": "Botnet",
    "Botnet Ares": "Botnet",
    "Infiltration": "Infiltration",
    "Infilteration": "Infiltration",
    "Heartbleed": "Heartbleed",
}


def find_dataset_dir() -> Path:
    """Locate the mounted improved-cicids2017-and-csecicids2018 directory recursively."""
    for p in INPUT_ROOT.rglob("CICIDS2017_improved"):
        if p.is_dir():
            return p.parent
    all_paths = [str(p) for p in INPUT_ROOT.rglob("*") if p.is_dir()][:30]
    raise FileNotFoundError(f"Could not find CICIDS2017_improved under {INPUT_ROOT}: {all_paths}")


def map_clean_label(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Map DistriNet labels: relabel 'Attempted' flows to BENIGN per Engelen/Liu et al."""
    raw_label = df["Label"].astype(str).str.strip()
    is_attempted = raw_label.str.contains("Attempted", case=False, na=False)
    if "Attempted Category" in df.columns:
        is_attempted = is_attempted | (df["Attempted Category"] != -1)

    clean_label = raw_label.where(~is_attempted, "BENIGN")
    family = clean_label.map(lambda x: FAMILY_MAP.get(x, "Other"))
    return clean_label, family


def downcast_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast float64->float32 and int64->int32 for compact storage."""
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = df[col].astype(np.float32)
    for col in df.select_dtypes(include=["int64"]).columns:
        cmin, cmax = df[col].min(), df[col].max()
        if cmin >= np.iinfo(np.int32).min and cmax <= np.iinfo(np.int32).max:
            df[col] = df[col].astype(np.int32)
    return df


def load_and_audit_2017(base_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Load all 5 days of CICIDS2017_improved, audit, and return consolidated DataFrame."""
    dir_2017 = base_dir / "CICIDS2017_improved"
    days = ["monday.csv", "tuesday.csv", "wednesday.csv", "thursday.csv", "friday.csv"]
    dfs = []
    audit_days = {}

    for day_file in days:
        fpath = dir_2017 / day_file
        t0 = time.time()
        df = pd.read_csv(fpath, low_memory=False)
        clean_lbl, fam = map_clean_label(df)
        df["Clean_Label"] = clean_lbl
        df["Attack_Family"] = fam
        df["Day"] = day_file.replace(".csv", "")

        num_cols = [
            c for c in df.columns
            if c not in DROP_IDENTIFIER_COLS + ["Label", "Clean_Label", "Attack_Family", "Day"]
            and pd.api.types.is_numeric_dtype(df[c])
        ]
        n_nan = int(df[num_cols].isna().sum().sum())
        n_inf = int(np.isinf(df[num_cols].to_numpy(dtype=np.float64, na_value=0.0)).sum())
        n_attempted = int((df["Clean_Label"] != df["Label"].astype(str).str.strip()).sum())

        audit_days[day_file] = {
            "rows": len(df),
            "cols": len(df.columns),
            "nan_count": n_nan,
            "inf_count": n_inf,
            "attempted_relabeled_to_benign": n_attempted,
            "raw_label_counts": df["Label"].value_counts().to_dict(),
            "family_counts": df["Attack_Family"].value_counts().to_dict(),
            "load_sec": round(time.time() - t0, 2),
        }
        df = downcast_numeric(df)
        dfs.append(df)
        print(f"[2017] Loaded {day_file}: {len(df):,} rows ({n_attempted:,} Attempted->BENIGN)")

    full_df = pd.concat(dfs, ignore_index=True)
    del dfs
    gc.collect()
    return full_df, audit_days


def sample_and_audit_2018(base_dir: Path, sample_per_file: int = 60000) -> tuple[pd.DataFrame, dict]:
    """Audit CSE-CIC-IDS2018_improved files and create a stratified cross-dataset sample."""
    dir_2018 = base_dir / "CSECICIDS2018_improved"
    csv_files = sorted(dir_2018.glob("*.csv"))
    audit_2018 = {}
    sampled_dfs = []
    rng = np.random.default_rng(42)

    for fpath in csv_files:
        t0 = time.time()
        # Read in chunks to avoid memory spikes on 4GB CSVs
        chunks = []
        total_rows = 0
        raw_counts: dict[str, int] = {}
        fam_counts: dict[str, int] = {}

        for chunk in pd.read_csv(fpath, chunksize=200_000, low_memory=False):
            total_rows += len(chunk)
            clean_lbl, fam = map_clean_label(chunk)
            chunk["Clean_Label"] = clean_lbl
            chunk["Attack_Family"] = fam
            chunk["Day"] = fpath.stem

            for k, v in chunk["Label"].value_counts().items():
                raw_counts[str(k)] = raw_counts.get(str(k), 0) + int(v)
            for k, v in chunk["Attack_Family"].value_counts().items():
                fam_counts[str(k)] = fam_counts.get(str(k), 0) + int(v)

            # Keep all attacks up to a cap + subsample benign
            is_atk = chunk["Attack_Family"] != "BENIGN"
            atk_df = chunk[is_atk]
            ben_df = chunk[~is_atk]
            if len(atk_df) > 15000:
                atk_df = atk_df.sample(n=15000, random_state=42)
            if len(ben_df) > 15000:
                ben_df = ben_df.sample(n=15000, random_state=42)
            chunks.append(downcast_numeric(pd.concat([atk_df, ben_df], ignore_index=True)))

        day_sample = pd.concat(chunks, ignore_index=True)
        if len(day_sample) > sample_per_file:
            day_sample = day_sample.sample(n=sample_per_file, random_state=42).reset_index(drop=True)
        sampled_dfs.append(day_sample)

        audit_2018[fpath.name] = {
            "total_rows": total_rows,
            "sampled_rows": len(day_sample),
            "raw_label_counts": raw_counts,
            "family_counts": fam_counts,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        print(f"[2018] Audited {fpath.name}: {total_rows:,} total rows -> sampled {len(day_sample):,}")
        gc.collect()

    df_2018 = pd.concat(sampled_dfs, ignore_index=True)
    return df_2018, audit_2018


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Return strict numeric flow feature columns excluding all identifiers and labels."""
    exclude = set(DROP_IDENTIFIER_COLS + ["Label", "Clean_Label", "Attack_Family", "Day"])
    cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    return sorted(cols)


def compute_dect_scores(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    clf: xgb.XGBClassifier,
    k: int = 10,
    max_ref_per_class: int = 25000,
) -> dict[str, np.ndarray]:
    """Compute Classifier Conformal p-value (p_clf), kNN Novelty p-value (p_nov), and DECT fused p-value."""
    rng = np.random.default_rng(42)

    # 1. Classifier predictions & nonconformity a(x) = 1 - P(y_hat | x)
    prob_cal = clf.predict_proba(X_cal)[:, 1]
    yhat_cal = (prob_cal >= 0.5).astype(int)
    conf_cal = np.where(yhat_cal == 1, prob_cal, 1.0 - prob_cal)
    nc_clf_cal = 1.0 - conf_cal

    prob_test = clf.predict_proba(X_test)[:, 1]
    yhat_test = (prob_test >= 0.5).astype(int)
    conf_test = np.where(yhat_test == 1, prob_test, 1.0 - prob_test)
    nc_clf_test = 1.0 - conf_test

    # Class-conditional (Mondrian by predicted class y_hat) p_clf
    p_clf = np.ones(len(X_test), dtype=np.float64)
    for c in [0, 1]:
        cal_c = np.sort(nc_clf_cal[yhat_cal == c])
        mask_c = yhat_test == c
        if len(cal_c) > 0 and np.any(mask_c):
            # Count how many cal scores >= test score
            idx = np.searchsorted(cal_c, nc_clf_test[mask_c], side="left")
            n_ge = len(cal_c) - idx
            p_clf[mask_c] = (1.0 + n_ge) / (len(cal_c) + 1.0)

    # 2. Class-conditional kNN novelty p_nov in robust-scaled log1p feature space
    X_tr_log = np.sign(X_train) * np.log1p(np.abs(X_train))
    X_cal_log = np.sign(X_cal) * np.log1p(np.abs(X_cal))
    X_te_log = np.sign(X_test) * np.log1p(np.abs(X_test))

    scaler = RobustScaler()
    X_tr_sc = np.clip(scaler.fit_transform(X_tr_log), -10.0, 10.0)
    X_cal_sc = np.clip(scaler.transform(X_cal_log), -10.0, 10.0)
    X_te_sc = np.clip(scaler.transform(X_te_log), -10.0, 10.0)

    p_nov = np.ones(len(X_test), dtype=np.float64)
    for c in [0, 1]:
        ref_idx = np.where(y_train == c)[0]
        if len(ref_idx) > max_ref_per_class:
            ref_idx = rng.choice(ref_idx, size=max_ref_per_class, replace=False)
        nn = NearestNeighbors(n_neighbors=min(k, len(ref_idx)), metric="euclidean", n_jobs=-1)
        nn.fit(X_tr_sc[ref_idx])

        cal_mask = yhat_cal == c
        te_mask = yhat_test == c
        if np.any(cal_mask) and np.any(te_mask):
            d_cal, _ = nn.kneighbors(X_cal_sc[cal_mask])
            s_cal = np.sort(d_cal.mean(axis=1))

            d_te, _ = nn.kneighbors(X_te_sc[te_mask])
            s_te = d_te.mean(axis=1)

            idx = np.searchsorted(s_cal, s_te, side="left")
            n_ge = len(s_cal) - idx
            p_nov[te_mask] = (1.0 + n_ge) / (len(s_cal) + 1.0)

    # 3. Dependency-valid Vovk-Wang / Bonferroni merges
    p_fuse_harmonic = np.minimum(1.0, 2.0 * np.minimum(p_clf, p_nov))
    p_fuse_arith = np.minimum(1.0, 2.0 * (0.5 * p_clf + 0.5 * p_nov))
    p_fuse_geom = np.minimum(1.0, np.exp(1.0) * np.sqrt(p_clf * p_nov))

    return {
        "prob_attack": prob_test,
        "yhat": yhat_test,
        "confidence": conf_test,
        "p_clf": p_clf,
        "p_nov": p_nov,
        "p_fuse_bonf": p_fuse_harmonic,
        "p_fuse_arith": p_fuse_arith,
        "p_fuse_geom": p_fuse_geom,
    }


def evaluate_triage_budgets(
    y_true: np.ndarray,
    scores: dict[str, np.ndarray],
    budgets: list[float] = [0.01, 0.02, 0.05, 0.10],
) -> dict:
    """Compare Classifier-only (p_clf), Novelty-only (p_nov), and DECT (p_fuse) across budgets B."""
    yhat = scores["yhat"]
    is_error = (yhat != y_true).astype(int)
    is_fn = ((y_true == 1) & (yhat == 0)).astype(int)
    total_errors = int(is_error.sum())
    total_fn = int(is_fn.sum())

    conf = scores["confidence"]
    err_conf = conf[is_error == 1]
    fn_conf = conf[is_fn == 1]

    summary = {
        "n_test": int(len(y_true)),
        "n_attacks": int((y_true == 1).sum()),
        "base_f1": float(f1_score(y_true, yhat, zero_division=0)),
        "base_recall": float(recall_score(y_true, yhat, zero_division=0)),
        "base_precision": float(precision_score(y_true, yhat, zero_division=0)),
        "total_errors": total_errors,
        "total_fn": total_fn,
        "frac_errors_conf_ge_090": float((err_conf >= 0.90).mean()) if len(err_conf) > 0 else 0.0,
        "frac_errors_conf_ge_095": float((err_conf >= 0.95).mean()) if len(err_conf) > 0 else 0.0,
        "frac_fn_conf_ge_090": float((fn_conf >= 0.90).mean()) if len(fn_conf) > 0 else 0.0,
        "frac_fn_conf_ge_095": float((fn_conf >= 0.95).mean()) if len(fn_conf) > 0 else 0.0,
        "budgets": {},
    }

    methods = {
        "D2_MSP": conf,  # lowest confidence deferred
        "D5_Conformal_Clf_Only": scores["p_clf"],
        "D7_Novelty_Only": scores["p_nov"],
        "D8_DECT_Bonf": scores["p_fuse_bonf"],
        "D8_DECT_Geom": scores["p_fuse_geom"],
        "D8_DECT_Arith": scores["p_fuse_arith"],
    }

    for b in budgets:
        k_defer = max(1, int(round(b * len(y_true))))
        b_key = f"B_{int(b*100)}pct"
        summary["budgets"][b_key] = {}
        for m_name, m_score in methods.items():
            # Break ties with minor jitter from rank
            order = np.argsort(m_score, kind="mergesort")
            deferred_idx = order[:k_defer]
            captured_err = int(is_error[deferred_idx].sum())
            captured_fn = int(is_fn[deferred_idx].sum())

            # Post-triage predictions assuming analyst resolves deferred flows
            yhat_post = yhat.copy()
            yhat_post[deferred_idx] = y_true[deferred_idx]

            summary["budgets"][b_key][m_name] = {
                "error_recall": float(captured_err / total_errors) if total_errors > 0 else 1.0,
                "fn_recall": float(captured_fn / total_fn) if total_fn > 0 else 1.0,
                "post_triage_f1": float(f1_score(y_true, yhat_post, zero_division=0)),
                "post_triage_recall": float(recall_score(y_true, yhat_post, zero_division=0)),
            }
    return summary


def run_pilot_experiments(df_2017: pd.DataFrame, df_2018: pd.DataFrame, feat_cols: list[str]) -> dict:
    """Run Week-3 Go/No-Go Pilot for P2 (Leave-One-Attack-Family-Out) and P3 (2017 -> 2018)."""
    rng = np.random.default_rng(42)
    pilot_results = {"P2_LOAFO": {}, "P3_CrossDataset": {}}

    # Clean feature matrix for 2017
    df_2017_clean = df_2017[df_2017["Attack_Family"].isin(["BENIGN", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Botnet"])].copy()
    X_all = df_2017_clean[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    y_all = (df_2017_clean["Attack_Family"] != "BENIGN").astype(int).to_numpy()
    fam_all = df_2017_clean["Attack_Family"].to_numpy()

    families = ["DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Botnet"]
    for held_out in families:
        t0 = time.time()
        is_held = fam_all == held_out
        in_dist_idx = np.where(~is_held)[0]
        held_idx = np.where(is_held)[0]

        # Subsample in-distribution for fast pilot (max 250k train, 50k cal, 50k in-dist test)
        rng.shuffle(in_dist_idx)
        n_tr = min(200_000, int(0.65 * len(in_dist_idx)))
        n_cal = min(50_000, int(0.175 * len(in_dist_idx)))
        n_te_id = min(50_000, len(in_dist_idx) - n_tr - n_cal)

        tr_idx = in_dist_idx[:n_tr]
        cal_idx = in_dist_idx[n_tr : n_tr + n_cal]
        te_id_idx = in_dist_idx[n_tr + n_cal : n_tr + n_cal + n_te_id]

        if len(held_idx) > 15_000:
            held_sub = rng.choice(held_idx, size=15_000, replace=False)
        else:
            held_sub = held_idx

        te_idx = np.concatenate([te_id_idx, held_sub])

        clf = xgb.XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X_all[tr_idx], y_all[tr_idx])

        scores = compute_dect_scores(
            X_all[tr_idx],
            y_all[tr_idx],
            X_all[cal_idx],
            y_all[cal_idx],
            X_all[te_idx],
            clf,
            k=10,
        )
        res = evaluate_triage_budgets(y_all[te_idx], scores)
        # Also record recall specifically on the held-out attack family
        held_mask = np.zeros(len(te_idx), dtype=bool)
        held_mask[len(te_id_idx) :] = True
        held_yhat = scores["yhat"][held_mask]
        held_conf = scores["confidence"][held_mask]
        held_fn = held_yhat == 0
        res["held_out_family"] = held_out
        res["held_out_count"] = int(len(held_sub))
        res["held_out_base_recall"] = float((held_yhat == 1).mean())
        res["held_out_fn_conf_ge_090"] = float((held_conf[held_fn] >= 0.90).mean()) if np.any(held_fn) else 0.0
        res["held_out_fn_conf_ge_095"] = float((held_conf[held_fn] >= 0.95).mean()) if np.any(held_fn) else 0.0
        res["elapsed_sec"] = round(time.time() - t0, 2)

        pilot_results["P2_LOAFO"][held_out] = res
        print(
            f"[P2 LOAFO: {held_out}] Base Recall on unseen={res['held_out_base_recall']:.3f} | "
            f"FN Conf>=0.90: {res['frac_fn_conf_ge_090']*100:.1f}% | "
            f"ErrRecall@5%: ClfOnly={res['budgets']['B_5pct']['D5_Conformal_Clf_Only']['error_recall']*100:.1f}% "
            f"vs DECT={res['budgets']['B_5pct']['D8_DECT_Geom']['error_recall']*100:.1f}%"
        )

    # P3: Cross-dataset 2017 -> 2018
    t0 = time.time()
    all_idx = np.arange(len(X_all))
    rng.shuffle(all_idx)
    tr_idx = all_idx[:250_000]
    cal_idx = all_idx[250_000:310_000]

    df_2018_clean = df_2018[df_2018["Attack_Family"].isin(["BENIGN", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Botnet"])].copy()
    if len(df_2018_clean) > 100_000:
        df_2018_clean = df_2018_clean.sample(n=100_000, random_state=42).reset_index(drop=True)

    X_2018 = df_2018_clean[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    y_2018 = (df_2018_clean["Attack_Family"] != "BENIGN").astype(int).to_numpy()

    clf_p3 = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    clf_p3.fit(X_all[tr_idx], y_all[tr_idx])
    scores_p3 = compute_dect_scores(
        X_all[tr_idx],
        y_all[tr_idx],
        X_all[cal_idx],
        y_all[cal_idx],
        X_2018,
        clf_p3,
        k=10,
    )
    res_p3 = evaluate_triage_budgets(y_2018, scores_p3)
    res_p3["elapsed_sec"] = round(time.time() - t0, 2)
    pilot_results["P3_CrossDataset"] = res_p3
    print(
        f"[P3 Cross-Dataset 2017->2018] Base F1={res_p3['base_f1']:.3f} | "
        f"Err Conf>=0.90: {res_p3['frac_errors_conf_ge_090']*100:.1f}% | "
        f"ErrRecall@5%: ClfOnly={res_p3['budgets']['B_5pct']['D5_Conformal_Clf_Only']['error_recall']*100:.1f}% "
        f"vs DECT={res_p3['budgets']['B_5pct']['D8_DECT_Geom']['error_recall']*100:.1f}%"
    )

    return pilot_results


def main() -> None:
    t_start = time.time()
    base_dir = find_dataset_dir()
    print(f"Found dataset root: {base_dir}")

    df_2017, audit_2017 = load_and_audit_2017(base_dir)
    df_2018, audit_2018 = sample_and_audit_2018(base_dir, sample_per_file=50_000)

    feat_2017 = get_feature_cols(df_2017)
    feat_2018 = get_feature_cols(df_2018)
    shared_features = sorted(list(set(feat_2017).intersection(set(feat_2018))))
    print(f"Shared numeric features between 2017 and 2018: {len(shared_features)}")

    # Save compact Parquet files for fast local download
    pq_2017 = OUT_DIR / "cicids2017_improved.parquet"
    pq_2018 = OUT_DIR / "csecicids2018_improved_sample.parquet"
    df_2017.to_parquet(pq_2017, index=False, compression="snappy")
    df_2018.to_parquet(pq_2018, index=False, compression="snappy")
    print(f"Saved Parquet files: {pq_2017.stat().st_size / 1e6:.1f} MB, {pq_2018.stat().st_size / 1e6:.1f} MB")

    # Run Go/No-Go Pilot (H0 + DECT prototype)
    pilot_res = run_pilot_experiments(df_2017, df_2018, shared_features)

    report = {
        "total_runtime_sec": round(time.time() - t_start, 2),
        "shared_feature_count": len(shared_features),
        "shared_features": shared_features,
        "audit_2017": audit_2017,
        "audit_2018": audit_2018,
        "pilot_results": pilot_res,
    }
    out_json = OUT_DIR / "phase2_audit_and_pilot.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Successfully wrote phase2_audit_and_pilot.json")


if __name__ == "__main__":
    main()
