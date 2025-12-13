from __future__ import annotations
import numpy as np


class LagEstimator:
    """
    Brute-force lag estimator for SL-CAS.
    Tests L ∈ {0, 1, ..., L_max} and picks the one minimizing
    prediction error or information criterion (AIC/BIC).
    """

    def __init__(self, backbone, criterion: str = "aic"):
        """
        Parameters
        ----------
        backbone : object with .drift(x) method
        criterion : {"aic", "bic", "mse"}
        """
        self.backbone = backbone
        self.criterion = criterion.lower()

    def score_lag(self, L: int, X: np.ndarray) -> float:
        """
        Compute score for a given lag L.
        X: array shape (T, n)
        """
        T, n = X.shape
        errors = []

        # We can't use first L timesteps because they need history.
        for t in range(L, T - 1):
            x_t = X[t]
            x_tp1 = X[t + 1]

            # fake an AugmentedState with only current block
            drift = self.backbone.ou_process.drift(x_t)
            x_pred = x_t + drift * self.backbone.dt

            err = np.linalg.norm(x_tp1 - x_pred)
            errors.append(err)

        errors = np.array(errors)
        mse = float(np.mean(errors ** 2))

        # Information criteria
        k = L + 1  # free parameters
        n_obs = max(1, len(errors))

        if self.criterion == "mse":
            return mse

        if self.criterion == "aic":
            return n_obs * np.log(mse + 1e-9) + 2 * k

        if self.criterion == "bic":
            return n_obs * np.log(mse + 1e-9) + k * np.log(n_obs)

        raise ValueError(f"Unknown criterion: {self.criterion}")

    def estimate(self, X: np.ndarray, L_max: int = 5) -> int:
        """
        Returns best lag L using chosen criterion.
        """
        best_L = None
        best_score = float("inf")

        for L in range(L_max + 1):
            s = self.score_lag(L, X)
            if s < best_score:
                best_score = s
                best_L = L

        return best_L
