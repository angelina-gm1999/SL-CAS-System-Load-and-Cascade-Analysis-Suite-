from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from slcascore.state.lagged import AugmentedState


@dataclass
class FilterState:
    """
    Container for the filter's internal state at a given time:

      - mean: AugmentedState (current + lags)
      - cov:  covariance of CURRENT block only
      - regime: optional discrete tag or scenario label

    NEW (optional, backward-compatible):
      - lambda_pred: predicted intensity at this step
      - lambda_post: posterior intensity after update
    """

    mean: AugmentedState
    cov: np.ndarray
    regime: Optional[str] = None

    # NEW OPTIONAL FIELDS (do NOT affect tests or structure)
    lambda_pred: Optional[float] = None
    lambda_post: Optional[float] = None

    # -----------------------------
    # VALIDATION
    # -----------------------------
    def __post_init__(self) -> None:
        cov = np.asarray(self.cov, dtype=float)

        if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
            raise ValueError("cov must be a square 2D matrix.")

        cur = self.mean.current().values
        if cur.ndim != 1:
            raise ValueError("AugmentedState.current().values must be a 1D vector.")

        if cov.shape[0] != cur.shape[0]:
            raise ValueError(
                f"Dimension mismatch: cov shape {cov.shape}, current block {cur.shape}."
            )

        self.cov = cov

    # -----------------------------
    # PROPERTIES
    # -----------------------------
    @property
    def dim(self) -> int:
        return self.cov.shape[0]

    def current_mean(self) -> np.ndarray:
        return self.mean.current().values.copy()

    # -----------------------------
    # COPY SUPPORT
    # -----------------------------
    def copy(self) -> "FilterState":
        return FilterState(
            mean=self.mean,
            cov=self.cov.copy(),
            regime=self.regime,
            lambda_pred=self.lambda_pred,
            lambda_post=self.lambda_post,
        )
