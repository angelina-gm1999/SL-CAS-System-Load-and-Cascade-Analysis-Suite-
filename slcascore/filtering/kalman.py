from __future__ import annotations

import numpy as np

from slcascore.filtering.filter_state import FilterState
from slcascore.state.lagged import AugmentedState
from slcascore.state.vector import StateVector


class KalmanFilter:
    """
    Basic linear Kalman Filter for sanity testing.

    Linear system:
        x_{t+1} = A x_t + w_t
        y_t     = H x_t + v_t

    where:
        w_t ~ N(0, Q)
        v_t ~ N(0, R)

    This is only used as a reference implementation to validate:
      - covariance updates
      - innovation handling
      - interaction with FilterState / AugmentedState
    """

    def __init__(self, A: np.ndarray, H: np.ndarray, Q: np.ndarray):
        A = np.asarray(A, dtype=float)
        H = np.asarray(H, dtype=float)
        Q = np.asarray(Q, dtype=float)

        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("A must be a square (n, n) matrix.")

        n = A.shape[0]

        if H.ndim != 2 or H.shape[1] != n:
            raise ValueError("H must have shape (m, n) with same n as A.")

        if Q.shape != (n, n):
            raise ValueError("Q must be shape (n, n) matching A.")

        self.A = A
        self.H = H
        self.Q = Q

    # ------------------------------------------------------------------
    # PREDICT STEP
    # ------------------------------------------------------------------
    def predict(self, fstate: FilterState) -> FilterState:
        """
        Predict next mean + covariance:

            x_pred = A x
            P_pred = A P A^T + Q

        Returns a NEW FilterState.
        """
        x = fstate.current_mean()   # ndarray (n,)
        P = fstate.cov              # (n, n)

        x_pred = self.A @ x
        P_pred = self.A @ P @ self.A.T + self.Q

        # Wrap predicted state into StateVector for AugmentedState
        x_pred_sv = StateVector(x_pred, fstate.mean.index_map)
        aug_next: AugmentedState = fstate.mean.shift_with(x_pred_sv)

        return FilterState(mean=aug_next, cov=P_pred, regime=fstate.regime)

    # ------------------------------------------------------------------
    # UPDATE STEP
    # ------------------------------------------------------------------
    def update(self, fstate: FilterState, y_obs: np.ndarray, R: np.ndarray) -> FilterState:
        """
        Standard Kalman update:

            y_pred = H x
            innov  = y_obs - y_pred
            S      = H P H^T + R
            K      = P H^T S^{-1}
            x_new  = x + K innov
            P_new  = (I - K H) P

        R must be (m, m) where m = number of rows of H.
        """
        x = fstate.current_mean()          # (n,)
        P = fstate.cov                     # (n, n)
        H = self.H

        y_obs = np.asarray(y_obs, dtype=float)
        R = np.asarray(R, dtype=float)

        m = H.shape[0]
        if y_obs.shape != (m,):
            raise ValueError(f"y_obs must be shape ({m},), got {y_obs.shape}.")
        if R.shape != (m, m):
            raise ValueError(f"R must be shape ({m}, {m}), got {R.shape}.")

        # Innovation
        y_pred = H @ x
        innov = y_obs - y_pred

        # Innovation covariance
        S = H @ P @ H.T + R

        # Kalman gain
        K = P @ H.T @ np.linalg.inv(S)

        # Updated mean
        x_new = x + K @ innov

        # Updated covariance
        I = np.eye(P.shape[0])
        P_new = (I - K @ H) @ P

        x_new_sv = StateVector(x_new, fstate.mean.index_map)
        aug_next: AugmentedState = fstate.mean.shift_with(x_new_sv)

        return FilterState(mean=aug_next, cov=P_new, regime=fstate.regime)
