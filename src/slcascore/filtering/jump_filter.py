from __future__ import annotations
import numpy as np


class JumpModel:
    """
    Generic jump model wrapper providing expected jump contribution and covariance.

    This does NOT simulate events. It just supplies:
        - expected jump vector E[J_t]
        - jump covariance Q_jump
        - optional discrete observed jump application

    It integrates into the EKF prediction/update steps.
    """

    def __init__(
        self,
        jump_size: np.ndarray,
        jump_var: np.ndarray,
    ):
        """
        Parameters
        ----------
        jump_size : np.ndarray
            Mean jump size per event (dim n).
        jump_var : np.ndarray
            Variance per event (diagonal, shape n).
        """
        self.jump_size = np.asarray(jump_size, dtype=float)
        self.jump_var = np.asarray(jump_var, dtype=float)

    # ---------------------------------------------------------
    # EXPECTED JUMP FOR PREDICTION STEP
    # ---------------------------------------------------------

    def expected_jump(self, intensity: float, dt: float) -> np.ndarray:
        """
        Expected jump E[J_t] = λ_t * dt * jump_size
        """
        return (intensity * dt) * self.jump_size

    def jump_cov(self, intensity: float, dt: float) -> np.ndarray:
        """
        Jump variance contribution:
            Q_jump = λ_t * dt * diag(jump_var)
        """
        return (intensity * dt) * np.diag(self.jump_var)

    # ---------------------------------------------------------
    # DISCRETE OBSERVED JUMPS
    # ---------------------------------------------------------

    def apply_observed_jump(self, mean: np.ndarray, n_events: int) -> np.ndarray:
        """
        Apply hard jump when an observed event count is known.

        mean_new = mean + n_events * jump_size
        """
        if n_events <= 0:
            return mean
        return mean + n_events * self.jump_size
