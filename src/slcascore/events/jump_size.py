from __future__ import annotations

import numpy as np
from typing import Dict, Any, List, Callable


# -------------------------------
# Distribution functions
# -------------------------------

def _normal(params, rng):
    mu = float(params.get("mu", 0.0))
    sigma = float(params.get("sigma", 1.0))
    return rng.normal(mu, sigma)


def _lognormal(params, rng):
    mu = float(params.get("mu", 0.0))
    sigma = float(params.get("sigma", 1.0))
    return rng.lognormal(mu, sigma)


def _exponential(params, rng):
    lam = float(params.get("lam", 1.0))
    if lam <= 0:
        raise ValueError("lambda must be positive for exponential distribution")
    return rng.exponential(1.0 / lam)


def _gamma(params, rng):
    shape = float(params.get("shape", 1.0))
    scale = float(params.get("scale", 1.0))
    if shape <= 0 or scale <= 0:
        raise ValueError("invalid gamma shape/scale")
    return rng.gamma(shape, scale)


def _uniform(params, rng):
    low = float(params.get("low", -1.0))
    high = float(params.get("high", 1.0))
    if high < low:
        raise ValueError("uniform high < low")
    return rng.uniform(low, high)


def _fixed(params, rng):
    return float(params.get("value", 0.0))


_DISTRIBUTION_DISPATCH = {
    "normal": _normal,
    "lognormal": _lognormal,
    "exponential": _exponential,
    "gamma": _gamma,
    "uniform": _uniform,
    "fixed": _fixed,
}


# -------------------------------
# Core API
# -------------------------------

def sample_jump_size(
    spec: Dict[str, Any] | None,
    rng: np.random.Generator | None = None
) -> float:
    """
    Sample a scalar jump size given a specification.

    spec:
      type: one of {"normal", "lognormal", "exponential", "gamma", "uniform", "fixed"}
      params: dict with parameters
      clip: [min, max] optional
      abs: bool (take absolute value)
    """
    if rng is None:
        rng = np.random.default_rng()

    if spec is None:
        return 0.0

    dtype = spec.get("type", "normal")
    params = spec.get("params", {}) or {}

    fn = _DISTRIBUTION_DISPATCH.get(dtype)
    if fn is None:
        raise ValueError(f"Unknown jump_size type: {dtype}")

    x = fn(params, rng)

    if spec.get("abs", False):
        x = abs(x)

    clip = spec.get("clip", None)
    if clip is not None:
        if not (isinstance(clip, (list, tuple)) and len(clip) == 2):
            raise ValueError("clip must be [min, max]")
        lo = float(clip[0])
        hi = float(clip[1])
        x = min(max(x, lo), hi)

    return float(x)


def sample_jump_sizes(
    specs: List[Dict[str, Any]],
    rng: np.random.Generator | None = None
) -> np.ndarray:
    """
    Vectorized sampling for multiple nodes.
    """
    n = len(specs)
    out = np.zeros(n, dtype=float)
    if rng is None:
        rng = np.random.default_rng()

    for i, sp in enumerate(specs):
        out[i] = sample_jump_size(sp, rng)

    return out
