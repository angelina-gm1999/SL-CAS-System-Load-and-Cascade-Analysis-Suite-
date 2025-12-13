from __future__ import annotations

import numpy as np
from typing import Dict, Any


def update_fatigue(
    fatigue: np.ndarray,
    jump_sizes: np.ndarray,
    node_specs: list[Dict[str, Any]],
    dt: float = 1.0,
) -> np.ndarray:
    """
    Update per-node fatigue score given jump sizes.

    Fatigue model (per node i):
        fatigue_next[i] = decay * fatigue[i] + alpha * |jump_sizes[i]|

    Where:
        decay in (0,1] (higher = slower forgetting)
        alpha >= 0 (higher = more impact from each jump)

    node_specs[i] may contain:
      "collapse_profile": {
          "alpha": float,
          "decay": float
      }

    If collapse_profile is missing, defaults:
      alpha = 1.0
      decay = exp(-dt / tau) with tau = 10 by default.
    """
    if fatigue.shape != jump_sizes.shape:
        raise ValueError("fatigue and jump_sizes must have same shape")

    n = fatigue.shape[0]
    if len(node_specs) != n:
        raise ValueError("node_specs length must match fatigue size")

    new_fatigue = np.empty_like(fatigue, dtype=float)

    for i in range(n):
        spec = node_specs[i].get("collapse_profile", {})
        alpha = float(spec.get("alpha", 1.0))

        # default timescale tau=10
        tau = float(spec.get("tau", 10.0))
        if tau <= 0:
            tau = 10.0
        # simple exponential decay in dt
        decay = float(spec.get("decay", np.exp(-dt / tau)))
        decay = max(0.0, min(decay, 1.0))

        prev = float(fatigue[i])
        jump_mag = abs(float(jump_sizes[i]))

        new_fatigue[i] = decay * prev + alpha * jump_mag

    return new_fatigue


def logistic_collapse_level(
    fatigue: np.ndarray,
    node_specs: list[Dict[str, Any]],
) -> np.ndarray:
    """
    Map fatigue to a continuous collapse level in [0,1] using a
    logistic profile per node.

    For node i:
        z = k * (fatigue[i] - mid)
        level[i] = 1 / (1 + exp(-z))

    collapse_profile fields:
      "logistic_k": float (steepness, default 2.0)
      "logistic_mid": float (midpoint, default 1.0)
    """
    n = fatigue.shape[0]
    if len(node_specs) != n:
        raise ValueError("node_specs length must match fatigue size")

    level = np.empty(n, dtype=float)

    for i in range(n):
        spec = node_specs[i].get("collapse_profile", {})
        k = float(spec.get("logistic_k", 2.0))
        mid = float(spec.get("logistic_mid", 1.0))

        z = k * (float(fatigue[i]) - mid)
        level[i] = 1.0 / (1.0 + np.exp(-z))

    return level


def discrete_collapse_regime(
    collapse_level: np.ndarray,
    node_specs: list[Dict[str, Any]],
) -> np.ndarray:
    """
    Map continuous collapse_level in [0,1] to discrete regimes.

    Per node i, we use thresholds:
      regime_thresholds: [t1, t2, ...] sorted

    Example:
      thresholds = [0.3, 0.7]

      level < 0.3  -> regime 0 (normal)
      0.3 <= level < 0.7 -> regime 1 (stressed)
      >= 0.7            -> regime 2 (collapse)

    If no thresholds given, default = [0.5]:

      level < 0.5 -> regime 0
      >= 0.5      -> regime 1
    """
    n = collapse_level.shape[0]
    if len(node_specs) != n:
        raise ValueError("node_specs length must match collapse_level size")

    regimes = np.zeros(n, dtype=int)

    for i in range(n):
        spec = node_specs[i].get("collapse_profile", {})
        thresholds = spec.get("regime_thresholds", [0.5])

        if not isinstance(thresholds, (list, tuple)) or len(thresholds) == 0:
            thresholds = [0.5]

        t_sorted = sorted(float(t) for t in thresholds)
        x = float(collapse_level[i])

        # find first threshold exceeded
        regime = 0
        for idx, t in enumerate(t_sorted):
            if x < t:
                break
            regime = idx + 1

        regimes[i] = regime

    return regimes
