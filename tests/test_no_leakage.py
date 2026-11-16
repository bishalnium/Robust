"""Unit tests enforcing strict data-leakage prevention across all splits (Task 3.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from robust.data import (
    IDENTIFIER_COLS,
    clean_and_map_labels,
    deduplicate_within_and_across_splits,
    get_numeric_feature_columns,
    split_p0_random,
    split_p1_time_block,
    split_p2_loafo,
    split_p3_cross_dataset,
)


def _make_synthetic_nids_df(n_rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    families = ["BENIGN", "DoS Hulk", "DDoS", "PortScan", "FTP-Patator", "Web Attack - XSS", "Bot", "DoS Hulk - Attempted"]
    probs = [0.45, 0.10, 0.10, 0.10, 0.08, 0.06, 0.06, 0.05]
    labels = rng.choice(families, size=n_rows, p=probs)

    base_ts = pd.date_range("2017-07-07 09:00:00", periods=n_rows, freq="15s")
    df = pd.DataFrame(
        {
            "Flow ID": [f"192.168.10.{i%254}-10.0.0.1-{i}" for i in range(n_rows)],
            "Src IP": [f"192.168.10.{i%254}" for i in range(n_rows)],
            "Src Port": rng.integers(1024, 65535, size=n_rows),
            "Dst IP": ["10.0.0.1"] * n_rows,
            "Dst Port": rng.choice([80, 443, 22, 21, 8080], size=n_rows),
            "Timestamp": base_ts.astype(str),
            "Flow Duration": rng.exponential(scale=1000.0, size=n_rows),
            "Total Fwd Packets": rng.poisson(lam=12.0, size=n_rows).astype(float),
            "Total Backward Packets": rng.poisson(lam=8.0, size=n_rows).astype(float),
            "Flow Bytes/s": rng.normal(loc=5000.0, scale=1500.0, size=n_rows),
            "Attempted Category": np.where(pd.Series(labels).str.contains("Attempted"), 1, -1),
            "Label": labels,
            "Day": "friday",
        }
    )
    # Inject some exact feature duplicates and Inf/NaN values
    df.loc[10:19, ["Dst Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Flow Bytes/s"]] = (
        df.loc[0:9, ["Dst Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Flow Bytes/s"]].to_numpy()
    )
    df.loc[25, "Flow Bytes/s"] = np.inf
    df.loc[26, "Flow Duration"] = np.nan
    return df


def test_identifiers_excluded_from_features() -> None:
    df = clean_and_map_labels(_make_synthetic_nids_df())
    feat_cols = get_numeric_feature_columns(df, drop_dst_port=False)
    for bad_col in IDENTIFIER_COLS + ["Label", "Clean_Label", "Attack_Family", "Day"]:
        assert bad_col not in feat_cols

    feat_no_port = get_numeric_feature_columns(df, drop_dst_port=True)
    assert "Dst Port" not in feat_no_port


def test_attempted_flows_relabeled_to_benign() -> None:
    raw_df = _make_synthetic_nids_df()
    cleaned = clean_and_map_labels(raw_df, attempted_policy="relabel_benign")
    attempted_rows = cleaned["Label"].str.contains("Attempted")
    assert attempted_rows.sum() > 0
    assert (cleaned.loc[attempted_rows, "Clean_Label"] == "BENIGN").all()
    assert (cleaned.loc[attempted_rows, "Attack_Family"] == "BENIGN").all()


def test_no_cross_split_duplicate_feature_vectors() -> None:
    df = clean_and_map_labels(_make_synthetic_nids_df(n_rows=1500))
    feat_cols = get_numeric_feature_columns(df)
    split = split_p1_time_block(df, feat_cols, block_minutes=5, seed=42, deduplicate=True)

    tr_hashes = set(pd.util.hash_pandas_object(pd.DataFrame(split.X_train), index=False))
    cal_hashes = set(pd.util.hash_pandas_object(pd.DataFrame(split.X_cal), index=False))
    te_hashes = set(pd.util.hash_pandas_object(pd.DataFrame(split.X_test), index=False))

    assert tr_hashes.isdisjoint(cal_hashes), "Leakage: Calibration contains rows identical to Train!"
    assert tr_hashes.isdisjoint(te_hashes), "Leakage: Test contains rows identical to Train!"
    assert cal_hashes.isdisjoint(te_hashes), "Leakage: Test contains rows identical to Calibration!"


def test_p2_loafo_strictly_excludes_unseen_family_from_train_and_cal() -> None:
    df = clean_and_map_labels(_make_synthetic_nids_df(n_rows=1800))
    feat_cols = get_numeric_feature_columns(df)

    for held_out in ["DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Botnet"]:
        split = split_p2_loafo(df, feat_cols, held_out_family=held_out, seed=42)
        assert held_out not in set(split.fam_train), f"{held_out} leaked into Train!"
        assert held_out not in set(split.fam_cal), f"{held_out} leaked into Calibration!"
        assert held_out in set(split.fam_test), f"{held_out} missing from Test!"
