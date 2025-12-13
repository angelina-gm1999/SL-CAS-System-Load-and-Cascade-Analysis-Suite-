from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from slcascore.filtering.filter_state import FilterState
from slcascore.state.lagged import AugmentedState
from slcascore.state.vector import StateVector
from slcascore.observation import ObservationModel, build_diagonal_observation_noise


JacobianFn = Callable[[AugmentedState], np.ndarray]


@dataclass
class ExtendedKalmanFilter:
    """
    Extended Kalman Filter (EKF) for SL-CAS with jump-aware and
    intensity-aware extensions.

    Supports:
      - nonlinear backbone prediction
      - Jacobian-based covariance update
      - nonlinear observation model
      - heteroskedastic measurement noise
      - jump-aware prediction & update
      - filtered intensity tracking (lambda_pred, lambda_post)
    """

    backbone: object
    jacobian_fn: JacobianFn
    obs_model: ObservationModel
    Q: np.ndarray
    base_var: float = 1e-3
    rel_var: float = 1e-2

    # Optional extensions
    jump_model: Optional[object] = None                # JumpModel
    intensity_fn: Optional[Callable[[np.ndarray], float]] = None  # λ(x)

    def __post_init__(self) -> None:
        Q = np.asarray(self.Q, dtype=float)
        if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
            raise ValueError("Q must be a square (n, n) matrix.")
        self.Q = Q

    # ------------------------------------------------------------------
    # PREDICT STEP
    # ------------------------------------------------------------------
    def predict(
        self,
        fstate: FilterState,
        controls: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
        dt: float = 1.0,
    ) -> FilterState:
        """
        EKF prediction including:
            - nonlinear backbone step
            - Jacobian-based covariance update
            - optional expected jump term
            - optional jump covariance
            - filtered intensity λ_pred
        """

        aug = fstate.mean
        P = fstate.cov

        if rng is None:
            rng = np.random.default_rng()

        # -------------------------------------------------------
        # 1. Nonlinear backbone step
        # -------------------------------------------------------
        x_next_sv: StateVector = self.backbone.step(aug, controls, rng)

        # Extract raw vector (StateVector → ndarray)
        x_pred = x_next_sv.values.copy()

        # -------------------------------------------------------
        # 2. Jacobian at current state
        # -------------------------------------------------------
        F_t = np.asarray(self.jacobian_fn(aug), dtype=float)
        if F_t.shape != P.shape:
            raise ValueError(
                f"Jacobian shape {F_t.shape} does not match covariance shape {P.shape}."
            )

        # -------------------------------------------------------
        # 3. Continuous covariance prediction
        # -------------------------------------------------------
        P_pred = F_t @ P @ F_t.T + self.Q

        # -------------------------------------------------------
        # 4. Jump-aware prediction
        # -------------------------------------------------------
        lambda_pred = None
        if self.jump_model is not None:
            # compute intensity from predicted state
            lam = (
                float(self.intensity_fn(x_pred))
                if self.intensity_fn is not None
                else 0.0
            )

            lambda_pred = lam

            # expected jump vector
            EJ = self.jump_model.expected_jump(lam, dt)
            x_pred = x_pred + EJ

            # jump covariance
            Qj = self.jump_model.jump_cov(lam, dt)
            P_pred = P_pred + Qj
        else:
            # still track intensity if provided
            if self.intensity_fn is not None:
                lambda_pred = float(self.intensity_fn(x_pred))

        # -------------------------------------------------------
        # 5. Advance lag structure
        # -------------------------------------------------------
        aug_next = aug.shift_with(StateVector(x_pred, aug.index_map))

        # -------------------------------------------------------
        # 6. Return new filter state (lambda_pred stored)
        # -------------------------------------------------------
        return FilterState(
            mean=aug_next,
            cov=P_pred,
            regime=fstate.regime,
            lambda_pred=lambda_pred,
            lambda_post=fstate.lambda_post,
        )

    # ------------------------------------------------------------------
    # UPDATE STEP
    # ------------------------------------------------------------------
    def update(
        self,
        fstate: FilterState,
        y_obs: np.ndarray,
        obs_info: Optional[dict] = None,
    ) -> FilterState:
        """
        EKF update including:
            - optional hard jump due to observed events
            - standard EKF update
            - posterior intensity λ_post update
        """

        x_pred = fstate.current_mean()  # (n,)
        P_pred = fstate.cov
        y_obs = np.asarray(y_obs, dtype=float)

        # -------------------------------------------------------
        # 1. HARD jump update (if observed event count provided)
        # -------------------------------------------------------
        if self.jump_model is not None and obs_info is not None:
            n_events = obs_info.get("events", 0)
            if n_events > 0:
                x_pred = self.jump_model.apply_observed_jump(x_pred, n_events)

        # -------------------------------------------------------
        # 2. Predict observation
        # -------------------------------------------------------
        y_pred = self.obs_model.predict(x_pred)
        if y_obs.shape != y_pred.shape:
            raise ValueError(
                f"Observation shape {y_obs.shape} does not match prediction {y_pred.shape}."
            )

        # -------------------------------------------------------
        # 3. Compute observation Jacobian
        # -------------------------------------------------------
        H_t = self.obs_model.jacobian(x_pred)

        # -------------------------------------------------------
        # 4. Measurement noise
        # -------------------------------------------------------
        R_t = build_diagonal_observation_noise(
            y_pred,
            base_var=self.base_var,
            rel_var=self.rel_var,
        )

        # -------------------------------------------------------
        # 5. Innovation + innovation covariance
        # -------------------------------------------------------
        innov = y_obs - y_pred
        S = H_t @ P_pred @ H_t.T + R_t

        # -------------------------------------------------------
        # 6. Kalman gain
        # -------------------------------------------------------
        K = P_pred @ H_t.T @ np.linalg.inv(S)

        # -------------------------------------------------------
        # 7. Posterior mean
        # -------------------------------------------------------
        x_new = x_pred + K @ innov

        # -------------------------------------------------------
        # 8. Posterior covariance
        # -------------------------------------------------------
        I = np.eye(P_pred.shape[0])
        P_new = (I - K @ H_t) @ P_pred

        # -------------------------------------------------------
        # 9. Update only current state block (lags unchanged)
        # -------------------------------------------------------
        aug_old = fstate.mean
        n = aug_old.index_map.dim
        L = aug_old.L

        full_vals = aug_old.values.copy()
        full_vals[:n] = x_new

        aug_updated = AugmentedState(full_vals, aug_old.index_map, L)

        # -------------------------------------------------------
        # 10. Posterior intensity
        # -------------------------------------------------------
        lambda_post = None
        if self.intensity_fn is not None:
            lambda_post = float(self.intensity_fn(x_new))

        # -------------------------------------------------------
        # 11. Return new filter state
        # -------------------------------------------------------
        return FilterState(
            mean=aug_updated,
            cov=P_new,
            regime=fstate.regime,
            lambda_pred=fstate.lambda_pred,
            lambda_post=lambda_post,
        )
