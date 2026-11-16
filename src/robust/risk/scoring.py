"""Risk Prioritization Heuristic for ROBUST SOC Triage Queue (Task 6.1)."""

from __future__ import annotations

import numpy as np

SEVERITY_WEIGHTS: dict[str, float] = {
    "BENIGN": 0.1,
    "PortScan": 0.4,
    "DoS": 0.7,
    "DDoS": 0.85,
    "BruteForce": 0.8,
    "WebAttack": 0.9,
    "Botnet": 0.95,
    "Infiltration": 1.0,
    "Heartbleed": 1.0,
}


def compute_risk_score(
    prob_attack: np.ndarray | float,
    p_nov: np.ndarray | float,
    predicted_family: str = "DoS",
    novelty_boost: float = 0.5,
) -> np.ndarray | float:
    """Compute bounded [0, 100] operational risk prioritization score.

    Explicitly documented as an operational prioritization heuristic combining
    predicted attack probability, attack-family severity weight, and conformal
    novelty evidence `(1 - p_nov)`.
    """
    sev = SEVERITY_WEIGHTS.get(predicted_family, 0.75)
    base_signal = np.maximum(prob_attack, 0.35 * (1.0 - p_nov))
    raw_score = 100.0 * base_signal * sev * (1.0 + novelty_boost * (1.0 - p_nov))
    return np.clip(raw_score, 0.0, 100.0)
