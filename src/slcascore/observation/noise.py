from __future__ import annotations

import numpy as np
from typing import Literal


# ------------------------------------------------------------------
# BASELINE NOISE RULE (kept for compatibility)
# ------------------------------------------------------------------

def build_diagonal_observation_noise(
    y: np.ndarray,
    base_var: float = 1e-3,
    rel_var: float = 1e-2,
) -> np.ndarray:
    """
    Legacy/simple noise rule.
    var_i = base_var + rel_var * |y_i|
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        raise ValueError("Observation y must be 1D.")

    var = base_var + rel_var * np.abs(y)
    return np.diag(var)


# ------------------------------------------------------------------
# HETEROSKEDASTIC NOISE MODELS
# ------------------------------------------------------------------

def noise_log(y: np.ndarray, base_var: float = 1e-4, scale: float = 1e-2) -> np.ndarray:
    """
    For KPIs in log-space: y = log(x).
    Variance grows with exp(y) = x.
    var_i = base_var + scale * exp(y_i)
    """
    y = np.asarray(y, dtype=float)
    var = base_var + scale * np.exp(y)
    return np.diag(var)


def noise_logit(y: np.ndarray, base_var: float = 1e-4, scale: float = 1e-2) -> np.ndarray:
    """
    For KPIs on (0,1) → y = logit(p).
    True-space variance ∝ p(1-p).
    Use:
        p = sigmoid(y)
        var_i = base_var + scale * p*(1-p)
    """
    y = np.asarray(y, dtype=float)
    p = 1.0 / (1.0 + np.exp(-y))
    var = base_var + scale * p * (1.0 - p)
    return np.diag(var)


def noise_identity(y: np.ndarray, base_var: float = 1e-3, scale: float = 1e-2) -> np.ndarray:
    """
    Default rule when KPI lives in R.
    var_i = base_var + scale * |y_i|
    """
    y = np.asarray(y, dtype=float)
    var = base_var + scale * np.abs(y)
    return np.diag(var)


# ------------------------------------------------------------------
# SENSOR NONLINEARITIES
# ------------------------------------------------------------------

def sensor_saturation_noise(
    y: np.ndarray,
    lower: float,
    upper: float,
    base_var: float = 1e-3,
    inflation: float = 10.0,
) -> np.ndarray:
    """
    Noise inflation when measurement approaches sensor bounds.
    For each i:
        dist = min(|y-lower|, |upper-y|)
        var = base_var * (1 + inflation / max(dist, eps))
    """
    y = np.asarray(y, dtype=float)
    eps = 1e-8

    dist_lower = np.abs(y - lower)
    dist_upper = np.abs(upper - y)
    dist = np.minimum(dist_lower, dist_upper)

    var = base_var * (1.0 + inflation / (np.maximum(dist, eps)))
    return np.diag(var)


def sensor_softplus_noise(
    y: np.ndarray,
    base_var: float = 1e-3,
    scale: float = 1.0,
) -> np.ndarray:
    """
    Smooth sensor nonlinearity:
        var_i = base_var + scale * softplus(|y_i|)
    Used when sensors have increasing variance with amplitude.
    """
    y = np.asarray(y, dtype=float)
    softplus = np.log1p(np.exp(np.abs(y)))
    var = base_var + scale * softplus
    return np.diag(var)


# ------------------------------------------------------------------
# ROUTER FUNCTION (used by ObservationModel)
# ------------------------------------------------------------------

def observation_noise(
    y: np.ndarray,
    rule: Literal["identity", "log", "logit", "saturation", "softplus"] = "identity",
    **kwargs,
) -> np.ndarray:
    """
    Unified noise builder.
    Dispatches to the correct heteroskedastic/sensor model.

    Parameters
    ----------
    y : transformed observation
    rule : str
        One of:
            "identity"   → var ∝ |y|
            "log"        → var ∝ exp(y)
            "logit"      → var ∝ p (1-p)
            "saturation" → variance inflates near sensor limits
            "softplus"   → variance increases smoothly with |y|

    kwargs : passed to underlying function
    """
    if rule == "identity":
        return noise_identity(y, **kwargs)
    elif rule == "log":
        return noise_log(y, **kwargs)
    elif rule == "logit":
        return noise_logit(y, **kwargs)
    elif rule == "saturation":
        return sensor_saturation_noise(y, **kwargs)
    elif rule == "softplus":
        return sensor_softplus_noise(y, **kwargs)
    else:
        raise ValueError(f"Unknown noise rule '{rule}'.")
