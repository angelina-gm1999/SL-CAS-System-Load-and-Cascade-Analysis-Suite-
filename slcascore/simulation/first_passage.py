from __future__ import annotations
from typing import Dict, List
import numpy as np


def first_passage_probability(results, node_id: str, horizon_steps: int) -> float:
    """
    Estimate P(τ_node <= H) from simulated paths.
    """
    count = 0
    total = len(results)

    for (out, _) in results:
        if node_id in out["failures"]:
            count += 1

    return count / total if total > 0 else 0.0


def detect_stress_windows(states: np.ndarray, threshold: float) -> List[int]:
    """
    Detect time indices where average state exceeds threshold.
    states shape: (T, n)
    """
    mean_state = states.mean(axis=1)
    return [t for t, v in enumerate(mean_state) if v >= threshold]
