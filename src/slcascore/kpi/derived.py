from __future__ import annotations
import numpy as np
from typing import Dict, Callable, Any, Optional


# =====================================================================
# GENERIC UTILITY FUNCTIONS (kept from your original file)
# =====================================================================

def moving_average(arr: np.ndarray, window: int) -> float:
    if arr is None or len(arr) == 0:
        return 0.0
    w = max(1, min(window, len(arr)))
    return float(np.mean(arr[-w:]))


def safe_ratio(a: float, b: float, eps: float = 1e-6) -> float:
    return float(a / (b + eps))


def zscore(x: float, mu: float, sigma: float, eps: float = 1e-6) -> float:
    return float((x - mu) / max(sigma, eps))


# =====================================================================
# REGISTRY FOR DERIVED KPI FUNCTIONS (V2-compatible)
# =====================================================================

_DERIVED_REGISTRY: Dict[str, Callable[[Dict[str, float], Dict[str, np.ndarray]], float]] = {}


def register_derived(name: str):
    """
    Decorator to register a derived KPI function.

    Function signature:
        f(base_dict, history_dict) -> float

    base_dict   = {"base_0": float, "base_1": ...}
    history_dict = {"base_0": np.ndarray([...]), ...}
    """
    def wrapper(fn):
        _DERIVED_REGISTRY[name.lower()] = fn
        return fn
    return wrapper


# =====================================================================
# BUILT-IN DERIVED FUNCTIONS FOR SL-CAS V2
# =====================================================================

@register_derived("slope")
def derived_slope(base, hist):
    h = hist.get("base_0")
    if h is None or len(h) < 2:
        return 0.0
    x = np.arange(len(h))
    A = np.vstack([x, np.ones_like(x)]).T
    m, _ = np.linalg.lstsq(A, h, rcond=None)[0]
    return float(m)


@register_derived("rolling_mean")
def derived_rolling_mean(base, hist):
    h = hist.get("base_0")
    if h is None or len(h) == 0:
        return float(base.get("base_0", 0.0))
    return float(np.mean(h))


@register_derived("rolling_std")
def derived_rolling_std(base, hist):
    h = hist.get("base_0")
    if h is None or len(h) == 0:
        return 0.0
    return float(np.std(h))


@register_derived("delta")
def derived_delta(base, hist):
    h = hist.get("base_0")
    if h is None or len(h) < 2:
        return 0.0
    return float(h[-1] - h[-2])


# =====================================================================
# OPTIONAL: register generic helpers as derived metrics for users
# =====================================================================

@register_derived("ma_5")
def derived_ma_5(base, hist):
    return moving_average(hist.get("base_0", np.zeros(0)), 5)


@register_derived("z_base0")
def derived_z_base0(base, hist):
    arr = hist.get("base_0", None)
    if arr is None or len(arr) == 0:
        return 0.0
    x = base.get("base_0", 0.0)
    return zscore(x, float(np.mean(arr)), float(np.std(arr)))


# =====================================================================
# PUBLIC API
# =====================================================================

def compute_derived(
    base_values: Dict[str, float],
    history: Dict[str, np.ndarray],
    output_dim: int,
    order: Dict[int, str],
) -> np.ndarray:
    """
    Evaluate derived KPIs for a node.

    order: index → KPI name
    """
    out = np.zeros(output_dim, dtype=float)

    for idx, name in order.items():
        key = name.lower()
        if key not in _DERIVED_REGISTRY:
            raise KeyError(f"Derived KPI '{name}' not registered.")
        fn = _DERIVED_REGISTRY[key]
        out[idx] = float(fn(base_values, history))

    return out
