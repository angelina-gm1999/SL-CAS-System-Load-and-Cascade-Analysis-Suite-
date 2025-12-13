from __future__ import annotations
import numpy as np

from slcascore.filtering.state_v2 import FilterStateV2


def ekf_predict_v2(
    fs: FilterStateV2,
    drift_fn,
    F: np.ndarray,
    Q: np.ndarray,
    dt: float,
) -> FilterStateV2:
    """
    Predict step:
        x = x + drift(x)*dt
        P = F P F^T + Q
    """
    x = fs.mean.copy()
    P = fs.cov.copy()

    dx = drift_fn(x)
    x_new = x + dx * dt

    P_new = F @ P @ F.T + Q

    return FilterStateV2(
        mean=x_new,
        cov=P_new,
        index_map=fs.index_map,
        reverse=fs.reverse
    )


def ekf_update_v2(
    fs: FilterStateV2,
    obs_value: float,
    obs_index: int,
    noise_var: float,
) -> FilterStateV2:
    """
    Scalar update:
        y = x[i] + noise
    """
    x = fs.mean.copy()
    P = fs.cov.copy()

    H = np.zeros((1, x.size))
    H[0, obs_index] = 1.0

    y_pred = float(x[obs_index])
    innov = float(obs_value - y_pred)

    # Innovation covariance S
    S_mat = H @ P @ H.T  # shape (1,1)
    S = float(S_mat[0, 0] + noise_var)

    # Kalman gain K
    K = (P @ H.T) / S  # shape (N,1)

    # Posterior mean
    x_new = x + K.flatten() * innov

    # Posterior covariance
    P_new = (np.eye(x.size) - K @ H) @ P

    return FilterStateV2(
        mean=x_new,
        cov=P_new,
        index_map=fs.index_map,
        reverse=fs.reverse
    )
