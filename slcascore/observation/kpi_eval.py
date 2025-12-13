from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from slcascore.state.vector import StateVector

import numpy as np

from slcascore.transforms import TransformRegistry


ArrayLike = Union[np.ndarray, "StateVector"]


@dataclass(frozen=True)
class KpiDefinition:
    """
    Minimal KPI definition for SL-CAS core:

        KPI = sum_i w_i * x_raw_i

    where x_raw is obtained by applying the inverse transform to
    the model-space state values.

    In reality you'll have richer KPI formulas, but this is enough
    to:
      - exercise the transform registry
      - keep the interface stable for future extensions.
    """

    name: str
    transform_key: str   # e.g. "strictly_positive", "unitless_0_1"
    weights: np.ndarray  # shape (n,)

    def __post_init__(self) -> None:
        w = np.asarray(self.weights, dtype=float)
        if w.ndim != 1:
            raise ValueError("KPI weights must be a 1D vector.")
        object.__setattr__(self, "weights", w)


def compute_kpi(
    state: ArrayLike,
    kpi_def: KpiDefinition,
    registry: TransformRegistry,
) -> float:
    """
    Compute a scalar KPI from model-space state:

      1. Get transform by key from registry.
      2. Apply inverse(...) to go back to raw units.
      3. Return dot(weights, x_raw).
    """
    if hasattr(state, "values"):
        y = np.asarray(state.values, dtype=float)
    else:
        y = np.asarray(state, dtype=float)

    if y.ndim != 1:
        raise ValueError("State must be a 1D vector for KPI computation.")

    if y.shape[0] != kpi_def.weights.shape[0]:
        raise ValueError(
            f"Dimension mismatch: state dim={y.shape[0]}, weights dim={kpi_def.weights.shape[0]}"
        )

    transform = registry.get(kpi_def.transform_key)
    x_raw = transform.inverse(y)

    return float(np.dot(kpi_def.weights, x_raw))
