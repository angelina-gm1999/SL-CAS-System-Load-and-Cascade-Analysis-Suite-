import numpy as np

def delta_variance(jac: np.ndarray, cov: np.ndarray) -> float:
    """
    Delta method uncertainty propagation.

    Computes:
        Var[f(x)] ≈ jac @ cov @ jac.T

    jac: 1D array, shape (n,)    – df/dx evaluated at mean
    cov: 2D array, shape (n, n) – covariance of x

    Returns:
        scalar variance estimate
    """
    jac = np.asarray(jac).reshape(1, -1)
    cov = np.asarray(cov)
    return float(jac @ cov @ jac.T)
