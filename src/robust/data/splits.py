"""Evaluation Protocol Splitters (P0, P1, P2, P3) for ROBUST (Task 3.2).

Protocols:
- P0: Stratified Random Split (60/20/20) — optimistic baseline
- P1: Time-Block Grouped Split (5-min contiguous windows) — eliminates intra-session leakage
- P2: Leave-One-Attack-Family-Out (LOAFO) — unseen zero-day attack shift
- P3: Cross-Dataset Transfer (2017 -> 2018) — network/environment shift (+ P3b target recalibration)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .cleaning import (
    ATTACK_FAMILIES_MAIN,
    deduplicate_within_and_across_splits,
    sanitize_feature_matrix,
)


@dataclass
class DataSplit:
    """Container for a leak-free Train / Calibration / Test split."""

    protocol: str
    feature_cols: list[str]
    X_train: np.ndarray
    y_train: np.ndarray
    fam_train: np.ndarray
    X_cal: np.ndarray
    y_cal: np.ndarray
    fam_cal: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    fam_test: np.ndarray
    held_out_family: str | None = None


def _pack_split(
    protocol: str,
    train_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    deduplicate: bool = True,
    held_out_family: str | None = None,
) -> DataSplit:
    if deduplicate:
        train_df, cal_df, test_df = deduplicate_within_and_across_splits(
            train_df, cal_df, test_df, feature_cols
        )

    return DataSplit(
        protocol=protocol,
        feature_cols=feature_cols,
        X_train=sanitize_feature_matrix(train_df, feature_cols),
        y_train=(train_df["Attack_Family"] != "BENIGN").astype(np.int32).to_numpy(),
        fam_train=train_df["Attack_Family"].astype(str).to_numpy(),
        X_cal=sanitize_feature_matrix(cal_df, feature_cols),
        y_cal=(cal_df["Attack_Family"] != "BENIGN").astype(np.int32).to_numpy(),
        fam_cal=cal_df["Attack_Family"].astype(str).to_numpy(),
        X_test=sanitize_feature_matrix(test_df, feature_cols),
        y_test=(test_df["Attack_Family"] != "BENIGN").astype(np.int32).to_numpy(),
        fam_test=test_df["Attack_Family"].astype(str).to_numpy(),
        held_out_family=held_out_family,
    )


def split_p0_random(
    df: pd.DataFrame,
    feature_cols: list[str],
    train_frac: float = 0.60,
    cal_frac: float = 0.20,
    seed: int = 42,
    deduplicate: bool = True,
) -> DataSplit:
    """Protocol P0: Stratified random split (60% Train, 20% Calibration, 20% Test)."""
    valid_families = ["BENIGN"] + ATTACK_FAMILIES_MAIN
    work_df = df[df["Attack_Family"].isin(valid_families)].reset_index(drop=True)

    train_df, temp_df = train_test_split(
        work_df,
        train_size=train_frac,
        stratify=work_df["Attack_Family"],
        random_state=seed,
    )
    rel_cal = cal_frac / (1.0 - train_frac)
    cal_df, test_df = train_test_split(
        temp_df,
        train_size=rel_cal,
        stratify=temp_df["Attack_Family"],
        random_state=seed + 1,
    )
    return _pack_split(
        protocol="P0_Random",
        train_df=train_df.reset_index(drop=True),
        cal_df=cal_df.reset_index(drop=True),
        test_df=test_df.reset_index(drop=True),
        feature_cols=feature_cols,
        deduplicate=deduplicate,
    )


def assign_time_blocks(df: pd.DataFrame, block_minutes: int = 5) -> pd.Series:
    """Assign each flow to a contiguous chronological time block.

    Uses 'Timestamp' if parseable; otherwise falls back to contiguous row-order blocks
    within each Day (since CIC-IDS CSVs are ordered chronologically by capture session).
    """
    if "Timestamp" in df.columns:
        ts = pd.to_datetime(df["Timestamp"], format="mixed", dayfirst=True, errors="coerce")
        if ts.notna().mean() > 0.90:
            floored = ts.dt.floor(f"{block_minutes}min").astype(str)
            day_prefix = df["Day"].astype(str) if "Day" in df.columns else "d0"
            return day_prefix + "_" + floored

    # Contiguous chronological row blocks (~2500 flows per 5-min window)
    day_col = df["Day"].astype(str) if "Day" in df.columns else pd.Series("d0", index=df.index)
    block_idx = np.arange(len(df)) // 2500
    return day_col + "_blk_" + pd.Series(block_idx, index=df.index).astype(str)


def split_p1_time_block(
    df: pd.DataFrame,
    feature_cols: list[str],
    block_minutes: int = 5,
    train_frac: float = 0.60,
    cal_frac: float = 0.20,
    seed: int = 42,
    deduplicate: bool = True,
) -> DataSplit:
    """Protocol P1: Time-Block Grouped Split.

    Every 5-minute time block is assigned *entirely* to Train, Calibration, or Test,
    stratified by the block's dominant attack family so that all families appear in
    Train, Cal, and Test while preventing intra-session burst leakage.
    """
    valid_families = ["BENIGN"] + ATTACK_FAMILIES_MAIN
    work_df = df[df["Attack_Family"].isin(valid_families)].copy().reset_index(drop=True)
    work_df["Time_Block"] = assign_time_blocks(work_df, block_minutes=block_minutes)

    # Summarize each block by its rarest non-benign family (or BENIGN if purely benign)
    block_groups = work_df.groupby("Time_Block")["Attack_Family"].apply(
        lambda s: s[s != "BENIGN"].mode().iloc[0] if (s != "BENIGN").any() else "BENIGN"
    )
    blocks = block_groups.index.to_numpy()
    block_labels = block_groups.to_numpy()

    rng = np.random.default_rng(seed)
    tr_blocks, cal_blocks, te_blocks = [], [], []
    extra_tr, extra_cal, extra_te = [], [], []

    for fam in np.unique(block_labels):
        fam_blks = blocks[block_labels == fam].copy()
        rng.shuffle(fam_blks)
        n = len(fam_blks)
        if n >= 3:
            n_tr = max(1, int(round(train_frac * n)))
            n_cal = max(1, int(round(cal_frac * n)))
            if n_tr + n_cal >= n:
                n_tr = max(1, n - 2)
                n_cal = 1
            tr_blocks.extend(fam_blks[:n_tr])
            cal_blocks.extend(fam_blks[n_tr : n_tr + n_cal])
            te_blocks.extend(fam_blks[n_tr + n_cal :])
        else:
            # If a rare family spans < 3 blocks, split its rows chronologically 60/20/20
            sub = work_df[work_df["Time_Block"].isin(set(fam_blks))].reset_index(drop=True)
            i1 = max(1, int(round(train_frac * len(sub))))
            i2 = max(i1 + 1, int(round((train_frac + cal_frac) * len(sub))))
            extra_tr.append(sub.iloc[:i1])
            extra_cal.append(sub.iloc[i1:i2])
            extra_te.append(sub.iloc[i2:])

    tr_set, cal_set, te_set = set(tr_blocks), set(cal_blocks), set(te_blocks)
    assert tr_set.isdisjoint(cal_set) and tr_set.isdisjoint(te_set) and cal_set.isdisjoint(te_set)

    train_df = pd.concat([work_df[work_df["Time_Block"].isin(tr_set)]] + extra_tr, ignore_index=True)
    cal_df = pd.concat([work_df[work_df["Time_Block"].isin(cal_set)]] + extra_cal, ignore_index=True)
    test_df = pd.concat([work_df[work_df["Time_Block"].isin(te_set)]] + extra_te, ignore_index=True)

    return _pack_split(
        protocol="P1_TimeBlock",
        train_df=train_df,
        cal_df=cal_df,
        test_df=test_df,
        feature_cols=feature_cols,
        deduplicate=deduplicate,
    )


def split_p2_loafo(
    df: pd.DataFrame,
    feature_cols: list[str],
    held_out_family: str,
    block_minutes: int = 5,
    max_held_out_test: int = 1200,
    seed: int = 42,
    deduplicate: bool = True,
) -> DataSplit:
    """Protocol P2: Leave-One-Attack-Family-Out (LOAFO).

    Removes `held_out_family` completely from Train and Calibration, and places
    held-out family flows (capped at `max_held_out_test` for realistic ~2-3% unseen
    attack base rate in the test window) alongside in-distribution time-block test flows.
    """
    if held_out_family not in ATTACK_FAMILIES_MAIN:
        raise ValueError(f"held_out_family must be one of {ATTACK_FAMILIES_MAIN}, got {held_out_family}")

    valid_families = ["BENIGN"] + ATTACK_FAMILIES_MAIN
    work_df = df[df["Attack_Family"].isin(valid_families)].copy().reset_index(drop=True)

    held_df = work_df[work_df["Attack_Family"] == held_out_family].reset_index(drop=True)
    if max_held_out_test > 0 and len(held_df) > max_held_out_test:
        held_df = held_df.sample(n=max_held_out_test, random_state=seed).reset_index(drop=True)
    in_dist_df = work_df[work_df["Attack_Family"] != held_out_family].reset_index(drop=True)

    # Split in-distribution data using P1 time-block split
    in_split = split_p1_time_block(
        in_dist_df,
        feature_cols=feature_cols,
        block_minutes=block_minutes,
        seed=seed,
        deduplicate=False,
    )

    # Reconstruct DataFrames to combine held_df with in-distribution test_df and deduplicate
    work_in = in_dist_df.copy()
    work_in["Time_Block"] = assign_time_blocks(work_in, block_minutes=block_minutes)
    block_groups = work_in.groupby("Time_Block")["Attack_Family"].apply(
        lambda s: s[s != "BENIGN"].mode().iloc[0] if (s != "BENIGN").any() else "BENIGN"
    )
    blocks = block_groups.index.to_numpy()
    block_labels = block_groups.to_numpy()

    rng = np.random.default_rng(seed)
    tr_blocks, cal_blocks, te_blocks = [], [], []
    for fam in np.unique(block_labels):
        fam_blks = blocks[block_labels == fam].copy()
        rng.shuffle(fam_blks)
        n = len(fam_blks)
        n_tr = max(1, int(round(0.60 * n)))
        n_cal = max(1, int(round(0.20 * n)))
        if n_tr + n_cal >= n and n >= 3:
            n_tr = max(1, n - 2)
            n_cal = 1
        tr_blocks.extend(fam_blks[:n_tr])
        cal_blocks.extend(fam_blks[n_tr : n_tr + n_cal])
        te_blocks.extend(fam_blks[n_tr + n_cal :])

    train_df = work_in[work_in["Time_Block"].isin(set(tr_blocks))].reset_index(drop=True)
    cal_df = work_in[work_in["Time_Block"].isin(set(cal_blocks))].reset_index(drop=True)
    test_id_df = work_in[work_in["Time_Block"].isin(set(te_blocks))].reset_index(drop=True)

    test_df = pd.concat([test_id_df, held_df], ignore_index=True)

    return _pack_split(
        protocol=f"P2_LOAFO_{held_out_family}",
        train_df=train_df,
        cal_df=cal_df,
        test_df=test_df,
        feature_cols=feature_cols,
        deduplicate=deduplicate,
        held_out_family=held_out_family,
    )


def split_p3_cross_dataset(
    source_df: pd.DataFrame,
    target_df: pd.DataFrame,
    feature_cols: list[str],
    recal_target_samples: int = 0,
    seed: int = 42,
    deduplicate: bool = True,
) -> DataSplit:
    """Protocol P3 (and P3b): Cross-Dataset Transfer (Source 2017 -> Target 2018).

    If `recal_target_samples > 0` (Protocol P3b), draws `recal_target_samples` labeled
    flows from `target_df` to serve as the calibration set C (testing whether small
    target recalibration restores triage performance without retraining the classifier).
    """
    valid_families = ["BENIGN"] + ATTACK_FAMILIES_MAIN
    src_work = source_df[source_df["Attack_Family"].isin(valid_families)].reset_index(drop=True)
    tgt_work = target_df[target_df["Attack_Family"].isin(valid_families)].reset_index(drop=True)

    train_df, cal_df = train_test_split(
        src_work,
        train_size=0.75,
        stratify=src_work["Attack_Family"],
        random_state=seed,
    )

    if recal_target_samples > 0 and recal_target_samples < len(tgt_work):
        cal_df, test_df = train_test_split(
            tgt_work,
            train_size=recal_target_samples,
            stratify=tgt_work["Attack_Family"],
            random_state=seed + 10,
        )
        proto_name = f"P3b_CrossDataset_Recal{recal_target_samples}"
    else:
        test_df = tgt_work
        proto_name = "P3_CrossDataset_ZeroShot"

    return _pack_split(
        protocol=proto_name,
        train_df=train_df.reset_index(drop=True),
        cal_df=cal_df.reset_index(drop=True),
        test_df=test_df.reset_index(drop=True),
        feature_cols=feature_cols,
        deduplicate=deduplicate,
    )
