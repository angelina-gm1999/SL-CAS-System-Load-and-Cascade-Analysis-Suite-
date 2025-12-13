from __future__ import annotations

import numpy as np


def rolling_volatility(innov: np.ndarray, window: int) -> np.ndarray:
    """
    Rolling (windowed) standard deviation of innovations.

    Parameters
    ----------
    innov : (T, m) array
        Innovations or returns.
    window : int
        Window size (>= 1).

    Returns
    -------
    vol : (T, m) array

    First (window-1) entries are NaN (insufficient history).
    """
    innov = np.asarray(innov, dtype=float)
    if innov.ndim != 2:
        raise ValueError("innov must be 2D (T, m).")

    T, m = innov.shape

    if window < 1:
        raise ValueError("window must be >= 1.")
    if window == 1:
        # std over a single point is zero
        return np.zeros_like(innov)

    vol = np.full((T, m), np.nan, dtype=float)

    for t in range(window - 1, T):
        window_slice = innov[t - window + 1 : t + 1]
        vol[t] = window_slice.std(axis=0, ddof=1)

    return vol


def volatility_score(
    vol: np.ndarray,
    baseline: float,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Simple normalized volatility score:

        score = vol / (baseline + eps)

    Typically:
      - baseline ~ typical historical volatility
      - score > 1  → elevated volatility
      - score >> 1 → stressed regime

    Parameters
    ----------
    vol : array
        Volatility (any shape).
    baseline : float
        Reference scale.
    eps : float
        Numerical guard for division.

    Returns
    -------
    score : array (same shape as vol)
    """
    vol = np.asarray(vol, dtype=float)
    if baseline <= 0:
        raise ValueError("baseline must be positive.")

    return vol / (baseline + eps)
