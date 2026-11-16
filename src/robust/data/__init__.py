"""Data loading, cleaning, deduplication, and leak-free evaluation splitting for ROBUST."""

from .cleaning import (
    ATTACK_FAMILIES_MAIN,
    FAMILY_MAP,
    IDENTIFIER_COLS,
    clean_and_map_labels,
    deduplicate_within_and_across_splits,
    get_numeric_feature_columns,
)
from .splits import (
    DataSplit,
    split_p0_random,
    split_p1_time_block,
    split_p2_loafo,
    split_p3_cross_dataset,
)

__all__ = [
    "ATTACK_FAMILIES_MAIN",
    "FAMILY_MAP",
    "IDENTIFIER_COLS",
    "DataSplit",
    "clean_and_map_labels",
    "deduplicate_within_and_across_splits",
    "get_numeric_feature_columns",
    "split_p0_random",
    "split_p1_time_block",
    "split_p2_loafo",
    "split_p3_cross_dataset",
]
