from __future__ import annotations
import numpy as np
from typing import Optional, Callable, Dict, Any


# ----------------------------------------------------------------------
# Core normalization helpers
# ----------------------------------------------------------------------

def minmax(x, lo, hi):
    if hi <= lo:
        raise ValueError("Invalid minmax range: hi <= lo")
    return float((x - lo) / (hi - lo))


def logistic(x, k=10.0, x0=0.0):
    return float(1.0 / (1.0 + np.exp(-k * (x - x0))))


def capped_ratio(x, cap=1.0):
    if cap <= 0:
        raise ValueError("cap must be > 0")
    return float(min(1.0, x / cap))


def safe_div(a, b, eps=1e-6):
    return float(a / (b + eps))


# ----------------------------------------------------------------------
# KPI-specific normalizers
# ----------------------------------------------------------------------

def normalize_load(x, params=None):
    """Load: softened minmax scaling."""
    p = params or {}
    lo = p.get("min", 0.0)
    hi = p.get("max", 100.0)
    nm = minmax(x, lo, hi)
    nm = np.clip(nm, 0.0, 1.0)
    return float(np.clip(nm ** 0.9, 0.0, 1.0))


def normalize_latency(x, params=None):
    p = params or {}
    scale = p.get("scale", 100.0)
    return float(np.clip(1.0 - np.exp(-x / scale), 0.0, 1.0))


def normalize_variance(x, params=None):
    p = params or {}
    k = p.get("k", 5.0)
    x0 = p.get("x0", 1.0)
    return float(np.clip(logistic(x, k=k, x0=x0), 0.0, 1.0))


def normalize_rate(x, params=None):
    p = params or {}
    cap = p.get("cap", 1.0)
    return float(np.clip(capped_ratio(x, cap=cap), 0.0, 1.0))


def normalize_resilience_deficit(x, params=None):
    p = params or {}
    scale = p.get("scale", 1.0)
    return float(np.clip(minmax(x, 0.0, scale), 0.0, 1.0))


def normalize_reliability_deficit(x, params=None):
    p = params or {}
    scale = p.get("scale", 1.0)
    return float(np.clip(minmax(x, 0.0, scale), 0.0, 1.0))


def normalize_external_shock(x, params=None):
    p = params or {}
    k = p.get("k", 4.0)
    x0 = p.get("x0", 0.0)
    return float(np.clip(logistic(x, k=k, x0=x0), 0.0, 1.0))


# ----------------------------------------------------------------------
# Registration
# ----------------------------------------------------------------------

NORMALIZERS: Dict[str, Callable[[float, Optional[Dict[str, Any]]], float]] = {
    "load": normalize_load,
    "latency": normalize_latency,
    "variance": normalize_variance,
    "failure_rate": normalize_rate,
    "error_rate": normalize_rate,
    "resilience_deficit": normalize_resilience_deficit,
    "reliability_deficit": normalize_reliability_deficit,
    "external_shock": normalize_external_shock,
}


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------

def normalize(
    kpi_name: str,
    value: float,
    params: Optional[Dict[str, Any]] = None
) -> float:
    name = kpi_name.lower()
    if name not in NORMALIZERS:
        raise KeyError(f"No normalizer registered for KPI '{kpi_name}'")
    fn = NORMALIZERS[name]
    return float(fn(value, params))
