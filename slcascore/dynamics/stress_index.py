from __future__ import annotations
import numpy as np
from typing import Dict


# ============================================================
# Default weights for Stress Index combination
# You can tune or override per node class later.
# ============================================================

DEFAULT_SI_WEIGHTS = {
    "load": 0.22,
    "latency": 0.18,
    "variance": 0.18,
    "reliability_deficit": 0.12,
    "resilience_deficit": 0.12,
    "acceleration": 0.18,
}


# ============================================================
# Stress Index Function
# Expects normalized KPI values ∈ [0,1].
# ============================================================

def compute_stress_index(
    buckets: Dict[str, float],
    weights: Dict[str, float] | None = None,
) -> float:
    """
    Compute SI = sum(weights_i * bucket_i).

    Parameters
    ----------
    buckets : dict
        {
            "load": float,
            "latency": float,
            "variance": float,
            "reliability_deficit": float,
            "resilience_deficit": float,
            "acceleration": float
        }
        All values expected in [0,1].

    weights : dict, optional
        Override weights. Must match bucket keys if provided.

    Returns
    -------
    float
        Stress Index ∈ [0,1].
    """

    if weights is None:
        weights = DEFAULT_SI_WEIGHTS

    SI = 0.0
    for key, w in weights.items():
        v = float(buckets.get(key, 0.0))
        SI += w * v

    # Final SI clamped to [0,1]
    return float(np.clip(SI, 0.0, 1.0))
