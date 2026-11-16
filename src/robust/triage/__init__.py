"""Dual-Evidence Conformal Triage (DECT) package."""

from .conformal import MondrianClassifierConformal
from .merge import merge_pvalues
from .novelty import ClassConditionalKNNNovelty
from .policies import DECTTriageEngine, DualThresholdConformalBaseline, TriageScores

__all__ = [
    "ClassConditionalKNNNovelty",
    "DECTTriageEngine",
    "DualThresholdConformalBaseline",
    "MondrianClassifierConformal",
    "TriageScores",
    "merge_pvalues",
]
