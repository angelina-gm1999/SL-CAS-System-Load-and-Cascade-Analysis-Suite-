from __future__ import annotations

import numpy as np
from typing import Dict


def compute_domain_score(metrics: Dict[str, float]) -> float:
    """
    Combine detection metrics into a single domain score.

    Expected keys (all optional):
        - "pressure":         node pressure average
        - "acceleration":     aggregated acceleration magnitude
        - "volatility":       aggregated volatility score
        - "instability":      spectral radius or det(I-J) mapped scalar
        - "cascade_risk":     MC cascade probability

    Score is normalized ~0–1 automatically.
    """

    # Default weights (can tune later)
    weights = {
        "pressure": 0.25,
        "acceleration": 0.20,
        "volatility": 0.20,
        "instability": 0.25,
        "cascade_risk": 0.10,
    }

    score = 0.0
    total_w = 0.0

    for key, w in weights.items():
        if key in metrics and metrics[key] is not None:
            x = float(metrics[key])
            # clamp for safety
            x = max(0.0, min(1.0, x))
            score += w * x
            total_w += w

    if total_w == 0:
        return 0.0

    return score / total_w


def classify_domain_level(score: float) -> str:
    """
    Map normalized score to domain state L1–L5.

        L1: stable
        L2: early warning
        L3: stressed
        L4: high-risk
        L5: critical collapse trajectory
    """

    if score < 0.20:
        return "L1"
    elif score < 0.40:
        return "L2"
    elif score < 0.60:
        return "L3"
    elif score < 0.80:
        return "L4"
    else:
        return "L5"


def detect_domain_level(metrics: Dict[str, float]) -> Dict[str, float | str]:
    """
    Compute combined domain score and classification.
    """

    score = compute_domain_score(metrics)
    level = classify_domain_level(score)

    return {
        "score": score,
        "level": level,
    }
