from __future__ import annotations

import numpy as np


def spectral_radius(J: np.ndarray) -> float:
    """
    Compute the spectral radius of a square matrix J:

        rho(J) = max_i |lambda_i(J)|

    This is the basic stability indicator for the linearized system:

        x_{t+1} ≈ J x_t

    If rho(J) < 1 → locally stable (in discrete time).
    If rho(J) > 1 → locally unstable.
    """
    J = np.asarray(J, dtype=float)

    if J.ndim != 2 or J.shape[0] != J.shape[1]:
        raise ValueError("Jacobian J must be a square 2D matrix.")

    # eigenvalues may be complex even if J is real
    eigvals = np.linalg.eigvals(J)
    rho = np.max(np.abs(eigvals))

    return float(rho)


def stability_score(J: np.ndarray) -> float:
    """
    Simple scalar stability score based on the spectral radius:

        score = 1 - rho(J)

    Interpretation (discrete-time):
      - score > 0  → locally stable (margin to instability)
      - score = 0  → critical (on the edge)
      - score < 0  → unstable (by |score| amount)

    This is not a probability, just a normalized margin.
    """
    rho = spectral_radius(J)
    return float(1.0 - rho)
