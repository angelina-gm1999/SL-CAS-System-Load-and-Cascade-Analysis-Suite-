from __future__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass
class JumpIntensityCalibrationResult:
    lambda0: float
    beta: float


def calibrate_jump_intensity(
    states: np.ndarray,
    jump_counts: np.ndarray,
    min_lambda: float = 1e-6
) -> JumpIntensityCalibrationResult:
    """
    Fit λ = λ0 * exp(beta * s) using linear regression on:

        log(jump_counts + eps) = log(lambda0) + beta * s

    Parameters
    ----------
    states : np.ndarray
        1D array of stress/state values.
    jump_counts : np.ndarray
        1D array of observed jump counts at each timestep.
    min_lambda : float
        floor value to avoid log(0) issues.

    Returns
    -------
    JumpIntensityCalibrationResult
    """

    states = np.asarray(states, dtype=float).ravel()
    jump_counts = np.asarray(jump_counts, dtype=float).ravel()

    if states.shape != jump_counts.shape:
        raise ValueError("states and jump_counts must have the same shape")

    # avoid log(0)
    y = np.log(jump_counts + min_lambda)

    # linear regression: y = a + b*s
    X = np.column_stack([np.ones_like(states), states])
    coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
    a, b = coeffs

    lambda0 = float(np.exp(a))
    beta = float(b)

    return JumpIntensityCalibrationResult(lambda0=lambda0, beta=beta)
