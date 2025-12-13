from __future__ import annotations

import numpy as np


def innovation_stats(innov: np.ndarray, S: np.ndarray) -> dict:
    """
    Compute basic innovation diagnostics:

      - squared_norm:   innov^2 (L2 norm)
      - mahalanobis:    innov^T S^{-1} innov
      - dof:            dimension of innovation

    Parameters
    ----------
    innov : ndarray (m,)
        Innovation vector y_obs - y_pred.
    S : ndarray (m,m)
        Innovation covariance H P H^T + R.

    Returns
    -------
    dict with keys:
        'squared_norm', 'mahalanobis', 'dof'
    """
    innov = np.asarray(innov, dtype=float)
    S = np.asarray(S, dtype=float)

    if innov.ndim != 1:
        raise ValueError("innovation must be 1D.")
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError("S must be square.")
    if S.shape[0] != innov.shape[0]:
        raise ValueError("dim mismatch between innov and S.")

    squared_norm = float(np.dot(innov, innov))

    S_inv = np.linalg.inv(S)
    mahal = float(innov @ S_inv @ innov)

    return {
        "squared_norm": squared_norm,
        "mahalanobis": mahal,
        "dof": innov.shape[0],
    }


def log_likelihood(innov: np.ndarray, S: np.ndarray) -> float:
    """
    Gaussian log-likelihood for innovation:

        log p(innov | S) =
            -0.5 * (m log(2π) + log|S| + innov^T S^{-1} innov)

    Parameters
    ----------
    innov : ndarray (m,)
    S : ndarray (m,m)

    Returns
    -------
    float
    """
    innov = np.asarray(innov, dtype=float)
    S = np.asarray(S, dtype=float)

    m = innov.shape[0]

    _, sdet = np.linalg.slogdet(S)
    S_inv = np.linalg.inv(S)

    quad = float(innov @ S_inv @ innov)

    return float(-0.5 * (m * np.log(2 * np.pi) + sdet + quad))


def normalized_residual(innov: np.ndarray, S: np.ndarray) -> np.ndarray:
    """
    Normalized residual:

        r = L^{-1} innov

    where L is the Cholesky factor of S:

        S = L L^T

    So r ~ N(0, I).

    Parameters
    ----------
    innov : ndarray (m,)
    S : ndarray (m,m)

    Returns
    -------
    r : ndarray (m,)
    """
    innov = np.asarray(innov, dtype=float)
    S = np.asarray(S, dtype=float)

    L = np.linalg.cholesky(S)
    r = np.linalg.solve(L, innov)

    return r
