from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np

from .spec import (
    TransformSpec,
    TransformContext,
    IdentityTransform,
    PositiveLogTransform,
    UnitIntervalLogitTransform,
    BoundedLogitTransform,
    Log1pTransform,
)


EPS_LOG = 1e-8
EPS_LOGIT = 1e-8
EPS_BOUNDS = 1e-8


@dataclass(frozen=True)
class TransformRegistry:
    """
    Registry mapping transform keys → TransformSpec.
    Tests expect internal dict to be named _table.
    """

    _table: Dict[str, TransformSpec]

    @staticmethod
    def default() -> "TransformRegistry":
        tbl: Dict[str, TransformSpec] = {
            "identity": IdentityTransform(),
            "signed_additive": IdentityTransform(),

            "strictly_positive": PositiveLogTransform(eps_log=EPS_LOG),

            "unitless_0_1": UnitIntervalLogitTransform(eps_logit=EPS_LOGIT),
            "proportion": UnitIntervalLogitTransform(eps_logit=EPS_LOGIT),

            "nonnegative_count": Log1pTransform(),
            "log1p": Log1pTransform(),

            "bounded": BoundedLogitTransform(eps_bounds=EPS_BOUNDS),
        }
        return TransformRegistry(_table=tbl)

    # -----------------------------
    # Public API
    # -----------------------------
    def get(self, key: str) -> TransformSpec:
        if key not in self._table:
            raise KeyError(f"Unknown transform key '{key}'")
        return self._table[key]

    def forward(self, key: str, x: np.ndarray, bounds: Optional[Tuple[float, float]] = None):
        tr = self.get(key)
        ctx = TransformContext(bounds=bounds) if bounds else None
        return tr.forward(x, ctx)

    def inverse(self, key: str, y: np.ndarray, bounds: Optional[Tuple[float, float]] = None):
        tr = self.get(key)
        ctx = TransformContext(bounds=bounds) if bounds else None
        return tr.inverse(y, ctx)
