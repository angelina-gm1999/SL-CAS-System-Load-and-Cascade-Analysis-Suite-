from __future__ import annotations

import numpy as np
from typing import Dict


def compute_cascade_score(metrics: Dict[str, float]) -> float:
    """
    Combine cascade-related metrics into a single severity score in [0,1].

    Expected keys (all optional):
        - "cascade_prob": probability of any cascade occurring
        - "mean_size":    normalized average size (0 = none, 1 = full network)
        - "mean_depth":   normalized chain depth (0 = none, 1 = system-wide)
        - "p_big":        probability of a large (> threshold) cascade

    Score is a weighted normalized combination.
    """

    weights = {
        "cascade_prob": 0.4,
        "mean_size": 0.3,
        "mean_depth": 0.2,
        "p_big": 0.1,
    }

    score = 0.0
    total_w = 0.0

    for key, w in weights.items():
        if key in metrics and metrics[key] is not None:
            x = float(metrics[key])
            x = max(0.0, min(1.0, x))  # clamp
            score += w * x
            total_w += w

    if total_w == 0:
        return 0.0

    return score / total_w


def classify_cascade(score: float) -> str:
    """
    Map cascade score to C1–C5 categories:

        C1: minor
        C2: moderate
        C3: significant
        C4: severe
        C5: catastrophic / systemic
    """

    if score < 0.15:
        return "C1"
    elif score < 0.30:
        return "C2"
    elif score < 0.55:
        return "C3"
    elif score < 0.80:
        return "C4"
    else:
        return "C5"


def cascade_severity(metrics: Dict[str, float]) -> Dict[str, float | str]:
    """
    Produce both the cascade severity score and classification.
    """
    s = compute_cascade_score(metrics)
    c = classify_cascade(s)
    return {"score": s, "level": c}
