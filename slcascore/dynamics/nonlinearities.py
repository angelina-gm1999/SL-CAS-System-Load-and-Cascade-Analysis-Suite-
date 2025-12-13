from __future__ import annotations
import numpy as np


# ============================================================
# Basic nonlinearities used by SL-CAS backbone
# ============================================================

def phi_linear(x: np.ndarray) -> np.ndarray:
    return x

def dphi_linear(x: np.ndarray) -> np.ndarray:
    return np.ones_like(x)


def phi_tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)

def dphi_tanh(x: np.ndarray) -> np.ndarray:
    y = np.tanh(x)
    return 1.0 - y * y


def phi_softplus(x: np.ndarray) -> np.ndarray:
    # numerically safe softplus
    x = np.asarray(x, dtype=float)
    return np.where(x > 20, x, np.log1p(np.exp(x)))

def dphi_softplus(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    # logistic for derivative
    return 1.0 / (1.0 + np.exp(-x))


def phi_capped(x: np.ndarray, lo=-1.0, hi=1.0) -> np.ndarray:
    # smooth map into [lo, hi] using tanh
    x = np.asarray(x, dtype=float)
    return lo + (hi - lo) * (np.tanh(x) + 1.0) / 2.0

def dphi_capped(x: np.ndarray, lo=-1.0, hi=1.0) -> np.ndarray:
    scale = (hi - lo) / 2.0
    return scale * (1.0 - np.tanh(x) ** 2)


def phi_piecewise_threshold(
    x: np.ndarray,
    thresh: float = 0.0,
    low_slope: float = 0.1,
    high_slope: float = 1.0,
) -> np.ndarray:
    """
    Simple piecewise linear nonlinearity:
        x < thresh     → low_slope * x
        x >= thresh    → high_slope * x
    """
    x = np.asarray(x, dtype=float)
    return np.where(x < thresh, low_slope * x, high_slope * x)

def dphi_piecewise_threshold(
    x: np.ndarray,
    thresh: float = 0.0,
    low_slope: float = 0.1,
    high_slope: float = 1.0,
) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.where(x < thresh, low_slope, high_slope)
def apply_nonlinearity(name: str, x: float, params: dict) -> float:
    """
    Public API unified nonlinearity wrapper.
    Required by propagation + Jacobians + tests.
    """
    nl = name.lower()

    if nl == "linear":
        return float(x)

    if nl == "tanh":
        return float(phi_tanh(x))

    if nl == "softplus":
        return float(phi_softplus(x))

    if nl == "capped":
        lo = params.get("lo", -1.0)
        hi = params.get("hi", 1.0)
        return float(phi_capped(x, lo=lo, hi=hi))

    if nl == "piecewise":
        thr = params.get("thresh", 0.0)
        low_s = params.get("low_slope", 0.1)
        high_s = params.get("high_slope", 1.0)
        return float(phi_piecewise_threshold(x, thresh=thr,
                                             low_slope=low_s,
                                             high_slope=high_s))

    # fallback: linear
    return float(x)
