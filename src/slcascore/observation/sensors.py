
from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from slcascore.state.vector import StateVector

import numpy as np


ArrayLike = Union[np.ndarray, "StateVector"]  # StateVector is in slcascore.state.vector


@dataclass
class ObservationModel:
    """
    Simple linear observation model:

        y = H x

    where:
      - x is the state vector in model space (current state)
      - y is the observation vector

    For EKF purposes:
      - predict(x)   returns y
      - jacobian(x)  returns H (constant for linear sensors)
    """

    H: np.ndarray  # shape (m, n)

    def __post_init__(self) -> None:
        H = np.asarray(self.H, dtype=float)
        if H.ndim != 2:
            raise ValueError("H must be a 2D matrix.")
        object.__setattr__(self, "H", H)

    def predict(self, x: ArrayLike) -> np.ndarray:
        """
        Map state x (current state) to observation y.

        x can be:
          - np.ndarray
          - StateVector (anything with .values attribute)
        """
        if hasattr(x, "values"):
            x_arr = np.asarray(x.values, dtype=float)
        else:
            x_arr = np.asarray(x, dtype=float)

        if x_arr.ndim != 1:
            raise ValueError("State x must be a 1D vector.")

        if x_arr.shape[0] != self.H.shape[1]:
            raise ValueError(
                f"Dimension mismatch: H is {self.H.shape}, x is {x_arr.shape}."
            )

        return self.H @ x_arr

    def jacobian(self, x: ArrayLike) -> np.ndarray:
        """
        Jacobian of observation wrt state, dy/dx.

        For linear sensors, this is just H, independent of x.
        """
        # x is unused but kept for interface compatibility
        return self.H
