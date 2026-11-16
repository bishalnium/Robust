"""Dataset cleaning, label normalization, and cross-split deduplication (Task 3.1).

Addresses critical pitfalls documented by:
- Engelen et al. (WTMC 2021) & Liu et al. (IEEE CNS 2022): 'Attempted' attack payloads
- Lanvin et al. (CRiSIS 2022): packet/flow duplication artifacts
- Arp et al. (USENIX Security 2022): identifier & session data snooping
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

# Host, session, and chronological identifiers that must NEVER be fed to classifiers
IDENTIFIER_COLS: list[str] = [
    "id",
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Timestamp",
    "Attempted Category",
]

# Metadata columns added during ingestion
METADATA_COLS: list[str] = [
    "Label",
    "Clean_Label",
    "Attack_Family",
    "Day",
    "Time_Block",
]

# Standardized attack family mapping across CIC-IDS2017 and CSE-CIC-IDS2018 (DistriNet & Original)
FAMILY_MAP: dict[str, str] = {
    "BENIGN": "BENIGN",
    "Benign": "BENIGN",
    # DoS
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "DoS attacks-Hulk": "DoS",
    "DoS attacks-GoldenEye": "DoS",
    "DoS attacks-Slowloris": "DoS",
    "DoS attacks-SlowHTTPTest": "DoS",
    # DDoS
    "DDoS": "DDoS",
    "DDoS-LOIC-HTTP": "DDoS",
    "DDoS-LOIC-UDP": "DDoS",
    "DDoS-HOIC": "DDoS",
    "DDOS attack-HOIC": "DDoS",
    "DDOS attack-LOIC-UDP": "DDoS",
    "DDoS attacks-LOIC-HTTP": "DDoS",
    # PortScan
    "PortScan": "PortScan",
    "Portscan": "PortScan",
    "Infiltration - Portscan": "PortScan",
    # BruteForce
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "FTP-BruteForce": "BruteForce",
    "SSH-Bruteforce": "BruteForce",
    "SSH-BruteForce": "BruteForce",
    # WebAttack
    "Web Attack - Brute Force": "WebAttack",
    "Web Attack - XSS": "WebAttack",
    "Web Attack - Sql Injection": "WebAttack",
    "Web Attack - SQL Injection": "WebAttack",
    "Web Attack \x96 Brute Force": "WebAttack",
    "Web Attack \x96 XSS": "WebAttack",
    "Web Attack \x96 Sql Injection": "WebAttack",
    "Brute Force -Web": "WebAttack",
    "Brute Force -XSS": "WebAttack",
    "SQL Injection": "WebAttack",
    # Botnet
    "Bot": "Botnet",
    "Botnet": "Botnet",
    "Botnet Ares": "Botnet",
    # Rare probes (excluded from main training folds, used as extra OOD probes)
    "Infiltration": "Infiltration",
    "Infilteration": "Infiltration",
    "Heartbleed": "Heartbleed",
}

ATTACK_FAMILIES_MAIN: list[str] = [
    "DoS",
    "DDoS",
    "PortScan",
    "BruteForce",
    "WebAttack",
    "Botnet",
]


# Column harmonization between DistriNet CSE-CIC-IDS2018 Parquet and CIC-IDS2017 Improved
COLUMN_RENAME_2018_TO_2017: dict[str, str] = {
    "Total Fwd Packets": "Total Fwd Packet",
    "Total Backward Packets": "Total Bwd packets",
    "Fwd Packets Length Total": "Total Length of Fwd Packet",
    "Bwd Packets Length Total": "Total Length of Bwd Packet",
    "Avg Packet Size": "Average Packet Size",
    "Avg Fwd Segment Size": "Fwd Segment Size Avg",
    "Avg Bwd Segment Size": "Bwd Segment Size Avg",
    "Fwd Avg Bytes/Bulk": "Fwd Bytes/Bulk Avg",
    "Fwd Avg Packets/Bulk": "Fwd Packet/Bulk Avg",
    "Fwd Avg Bulk Rate": "Fwd Bulk Rate Avg",
    "Bwd Avg Bytes/Bulk": "Bwd Bytes/Bulk Avg",
    "Bwd Avg Packets/Bulk": "Bwd Packet/Bulk Avg",
    "Bwd Avg Bulk Rate": "Bwd Bulk Rate Avg",
    "Init Fwd Win Bytes": "FWD Init Win Bytes",
    "Init Bwd Win Bytes": "Bwd Init Win Bytes",
    "Fwd Act Data Packets": "Fwd Act Data Pkts",
}


def clean_and_map_labels(
    df: pd.DataFrame,
    attempted_policy: Literal["relabel_benign", "drop", "keep_attack"] = "relabel_benign",
) -> pd.DataFrame:
    """Normalize column names, labels, and handle DistriNet 'Attempted' flows."""
    out = df.rename(columns=COLUMN_RENAME_2018_TO_2017).copy()
    raw_lbl = out["Label"].astype(str).str.strip()

    is_attempted = raw_lbl.str.contains("Attempted", case=False, na=False)
    if "Attempted Category" in out.columns:
        is_attempted = is_attempted | (out["Attempted Category"] != -1)

    if attempted_policy == "drop":
        out = out.loc[~is_attempted].reset_index(drop=True)
        raw_lbl = out["Label"].astype(str).str.strip()
        clean_lbl = raw_lbl
    elif attempted_policy == "relabel_benign":
        clean_lbl = raw_lbl.where(~is_attempted, "BENIGN")
    elif attempted_policy == "keep_attack":
        clean_lbl = raw_lbl.str.replace(r"\s*-\s*Attempted$", "", regex=True).str.strip()
    else:
        raise ValueError(f"Unknown attempted_policy: {attempted_policy}")

    out["Clean_Label"] = clean_lbl
    out["Attack_Family"] = clean_lbl.map(lambda x: FAMILY_MAP.get(x, "Other"))
    return out


def get_numeric_feature_columns(
    df: pd.DataFrame,
    drop_dst_port: bool = False,
) -> list[str]:
    """Return sorted list of valid numeric flow features, excluding all identifiers/labels."""
    excluded = set(IDENTIFIER_COLS + METADATA_COLS)
    if drop_dst_port:
        excluded.update(["Dst Port", "Destination Port", "dst_port"])

    feature_cols = [
        c
        for c in df.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(df[c])
    ]
    return sorted(feature_cols)


def sanitize_feature_matrix(df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """Extract float32 feature matrix, replacing +-Inf and NaN with 0.0."""
    mat = (
        df[feature_cols]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=np.float32, copy=True)
    )
    return mat


def deduplicate_within_and_across_splits(
    train_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Remove exact feature duplicates within each split AND across train/cal/test boundaries.

    Ensures that no calibration row is identical to a training row, and no test row
    is identical to a training or calibration row on the active feature set.
    """
    # 1. Deduplicate within each split on feature_cols
    train_clean = train_df.drop_duplicates(subset=feature_cols, keep="first").reset_index(drop=True)
    cal_clean = cal_df.drop_duplicates(subset=feature_cols, keep="first").reset_index(drop=True)
    test_clean = test_df.drop_duplicates(subset=feature_cols, keep="first").reset_index(drop=True)

    # 2. Hash rows on sanitized float32 values to remove cross-split overlap fast
    tr_hashes = pd.util.hash_pandas_object(
        pd.DataFrame(sanitize_feature_matrix(train_clean, feature_cols)), index=False
    )
    tr_hash_set = set(tr_hashes.to_numpy())

    cal_hashes = pd.util.hash_pandas_object(
        pd.DataFrame(sanitize_feature_matrix(cal_clean, feature_cols)), index=False
    )
    cal_keep = ~cal_hashes.isin(tr_hash_set)
    cal_clean = cal_clean.loc[cal_keep.to_numpy()].reset_index(drop=True)

    seen_hashes = tr_hash_set.union(set(cal_hashes[cal_keep].to_numpy()))
    te_hashes = pd.util.hash_pandas_object(
        pd.DataFrame(sanitize_feature_matrix(test_clean, feature_cols)), index=False
    )
    te_keep = ~te_hashes.isin(seen_hashes)
    test_clean = test_clean.loc[te_keep.to_numpy()].reset_index(drop=True)

    return train_clean, cal_clean, test_clean
