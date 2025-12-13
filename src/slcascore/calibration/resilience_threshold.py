from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class ResilienceThresholdResult:
    threshold: float
    slope: float
    success: bool


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + np.exp(-z))


def calibrate_resilience_threshold(
    states: np.ndarray,
    collapse_flags: np.ndarray,
    max_iter: int = 200,
    lr: float = 0.01,
) -> ResilienceThresholdResult:
    """
    Fit a simple logistic model:
        P(collapse | s) = sigmoid(alpha * (s - tau))

    where:
        tau = resilience threshold
        alpha = slope

    Parameters
    ----------
    states : np.ndarray
        1D array of stress/load values.
    collapse_flags : np.ndarray
        1D array of 0/1 collapse indicators.
    max_iter : int
        Maximum gradient descent iterations.
    lr : float
        Learning rate.

    Returns
    -------
    ResilienceThresholdResult
    """

    states = np.asarray(states, dtype=float).reshape(-1)
    collapse_flags = np.asarray(collapse_flags, dtype=float).reshape(-1)

    if states.shape[0] != collapse_flags.shape[0]:
        raise ValueError("states and collapse_flags must have the same length")

    if states.shape[0] < 5:
        return ResilienceThresholdResult(threshold=np.nan, slope=1.0, success=False)

    # Initialize parameters
    tau = float(np.median(states))
    alpha = 1.0

    for _ in range(max_iter):
        z = alpha * (states - tau)
        p = _sigmoid(z)

        # Gradients for logistic loss
        dz = (p - collapse_flags)
        d_alpha = np.sum(dz * (states - tau))
        d_tau = np.sum(dz * (-alpha))

        # Update
        alpha -= lr * d_alpha
        tau -= lr * d_tau

        # Keep slope sane
        alpha = float(np.clip(alpha, -10, 10))

    return ResilienceThresholdResult(
        threshold=float(tau),
        slope=float(alpha),
        success=True,
    )
