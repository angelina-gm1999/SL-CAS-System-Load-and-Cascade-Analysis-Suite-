from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import List, Optional

from slcascore.filtering.filter_state import FilterState
from slcascore.filtering.ekf import ExtendedKalmanFilter


@dataclass
class RegimeState:
    """
    Holds the EKF state and probability for a single regime.
    """

    fstate: FilterState
    prob: float


@dataclass
class RegimeSwitchingEKF:
    """
    Hybrid HMM + EKF filter for SL-CAS.
    
    Each regime has:
        - its own EKF instance (usually with different parameters)
        - its own continuous state distribution
        - its own intensity/jump model options

    The HMM holds:
        - transition matrix A[i,j] = P(z_{t+1}=j | z_t=i)
        - N regimes
    """

    ekfs: List[ExtendedKalmanFilter]
    transition_matrix: np.ndarray  # shape (R, R)

    def __post_init__(self):
        A = np.asarray(self.transition_matrix, dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("transition_matrix must be square (R,R).")

        # Normalize rows
        row_sums = A.sum(axis=1, keepdims=True)
        if np.any(row_sums == 0):
            raise ValueError("transition_matrix contains a zero-sum row.")

        self.transition_matrix = A / row_sums

        self.R = A.shape[0]

        if len(self.ekfs) != self.R:
            raise ValueError("Number of EKF instances must match number of regimes.")

    # ------------------------------------------------------------------
    # INITIALIZE from a single FilterState
    # ------------------------------------------------------------------
    def initialize(self, fstate: FilterState, init_probs: np.ndarray) -> List[RegimeState]:
        init_probs = np.asarray(init_probs, dtype=float)

        if init_probs.shape[0] != self.R:
            raise ValueError("init_probs length must match number of regimes.")

        init_probs = init_probs / init_probs.sum()

        return [
            RegimeState(fstate=fstate, prob=float(init_probs[i]))
            for i in range(self.R)
        ]

    # ------------------------------------------------------------------
    # PREDICT STEP
    # ------------------------------------------------------------------
    def predict(self, regimes: List[RegimeState], controls=None, rng=None, dt=1.0):
        """
        Predict each regime with its own EKF,
        then apply the HMM transition to update regime probabilities.
        """

        R = self.R
        new_states: List[RegimeState] = []

        # 1) EKF prediction for each regime independently
        preds = []
        for i in range(R):
            rs = regimes[i]
            ekf_i = self.ekfs[i]
            preds.append(ekf_i.predict(rs.fstate, controls=controls, rng=rng, dt=dt))

        # 2) HMM probability propagation
        old_probs = np.array([rs.prob for rs in regimes])
        new_probs = old_probs @ self.transition_matrix  # shape (R,)

        # Normalize (prevent drift)
        new_probs = new_probs / new_probs.sum()

        # 3) Pack
        for i in range(R):
            new_states.append(RegimeState(fstate=preds[i], prob=float(new_probs[i])))

        return new_states

    # ------------------------------------------------------------------
    # UPDATE STEP
    # ------------------------------------------------------------------
    def update(self, regimes: List[RegimeState], y_obs: np.ndarray, obs_info=None):
        """
        Update each regime’s EKF with the likelihood from the observation.
        Then apply Bayesian weighting to compute posterior regime probabilities.
        """

        R = self.R
        updated_states: List[RegimeState] = []
        likelihoods = np.zeros(R)

        # 1) EKF update for each regime
        for i in range(R):
            rs = regimes[i]
            ekf_i = self.ekfs[i]

            # EKF update
            post = ekf_i.update(rs.fstate, y_obs, obs_info=obs_info)
            updated_states.append(RegimeState(fstate=post, prob=rs.prob))

            # Likelihood = Gaussian of innovation
            # Retrieve prior mean, prior covariance, innovation covariance (S)
            x_pred = rs.fstate.current_mean()
            y_pred = ekf_i.obs_model.predict(x_pred)

            innov = y_obs - y_pred
            H_t = ekf_i.obs_model.jacobian(x_pred)

            P_pred = rs.fstate.cov
            R_t = ekf_i.base_var + ekf_i.rel_var * np.abs(y_pred)
            R_mat = np.diag(R_t)
            S = H_t @ P_pred @ H_t.T + R_mat

            # Gaussian likelihood
            try:
                detS = np.linalg.det(S)
                invS = np.linalg.inv(S)
                exponent = -0.5 * (innov.T @ invS @ innov)
                likelihoods[i] = np.exp(exponent) / np.sqrt((2 * np.pi) ** len(innov) * detS)
            except np.linalg.LinAlgError:
                likelihoods[i] = 1e-12  # fallback if S is singular

        # 2) Multiply old probs by likelihoods
        weights = np.array([rs.prob for rs in updated_states]) * likelihoods

        if weights.sum() <= 0:
            # degenerate → fallback equal weights
            weights = np.ones(R)
        weights = weights / weights.sum()

        # 3) Write posterior probs
        for i in range(R):
            updated_states[i].prob = float(weights[i])

        return updated_states
