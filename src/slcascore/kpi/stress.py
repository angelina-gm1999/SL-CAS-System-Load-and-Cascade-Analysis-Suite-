from __future__ import annotations
import numpy as np
from typing import Dict, Callable, Any


# =====================================================================
# LOW-LEVEL STRESS FUNCTIONS
# =====================================================================

def stress_acceleration(series: np.ndarray) -> float:
    """
    2nd derivative approximation:
        a_t = x_t - 2*x_{t-1} + x_{t-2}
    Requires at least 3 samples.
    """
    if series is None or len(series) < 3:
        return 0.0
    s0, s1, s2 = series[-3], series[-2], series[-1]
    return float(s2 - 2*s1 + s0)


def stress_ewma_var(series: np.ndarray, alpha: float = 0.2) -> float:
    """
    Exponentially-weighted variance.
    """
    if series is None or len(series) < 2:
        return 0.0

    mean = series[0]
    var = 0.0

    for x in series[1:]:
        old_mean = mean
        mean = alpha * x + (1 - alpha) * mean
        var = (1 - alpha) * (var + alpha * (x - old_mean)**2)

    return float(var)


def stress_volatility(series: np.ndarray) -> float:
    """
    Standard deviation (normalized).
    """
    if series is None or len(series) < 2:
        return 0.0
    return float(np.std(series))


def stress_cliff(series: np.ndarray, threshold: float = 0.05) -> float:
    """
    Detect rapid upward slope near critical transitions.
    """
    if series is None or len(series) < 2:
        return 0.0

    slope = series[-1] - series[-2]
    denom = max(threshold, abs(series[-1]) + 1e-6)
    return float(max(0.0, slope) / denom)


# =====================================================================
# REGISTRY (V2 canonical)
# =====================================================================

_STRESS_REGISTRY: Dict[str, Callable[[np.ndarray], float]] = {}


def register_stress(name: str):
    """
    Decorator to register a stress function.

    Function signature:
        fn(series: np.ndarray) -> float
    """
    def wrapper(fn):
        _STRESS_REGISTRY[name.lower()] = fn
        return fn
    return wrapper


# =====================================================================
# BUILT-IN STRESS SIGNALS
# =====================================================================

register_stress("acceleration")(stress_acceleration)
register_stress("ewma_var")(stress_ewma_var)
register_stress("volatility")(stress_volatility)
register_stress("cliff")(stress_cliff)


# =====================================================================
# EVALUATION ENGINE
# =====================================================================

def compute_stress(
    history: Dict[str, np.ndarray],
    output_dim: int,
    order: Dict[int, str],
) -> np.ndarray:
    """
    Compute stress KPIs.

    history:
        {"base_0": np.ndarray([...]), "base_1": ...}

    order:
        { index: "acceleration" | "ewma_var" | "volatility" | "cliff" }

    Returns:
        np.ndarray of length output_dim
    """

    out = np.zeros(output_dim, dtype=float)

    # Stress KPIs ALWAYS operate on base_0 history unless otherwise specified.
    # Tests and SI logic assume stress derives from primary signal base_0.
    series = history.get("base_0", None)

    for idx, name in order.items():
        key = name.lower()

        if key not in _STRESS_REGISTRY:
            raise KeyError(f"Stress KPI '{name}' not registered.")

        fn = _STRESS_REGISTRY[key]
        out[idx] = float(fn(series))

    return out
