from __future__ import annotations
import numpy as np
from typing import List, Dict, Any


class DiagnosticsStorage:
    """
    Store per-step filtering diagnostics:
      - innovation vector
      - S_t (innovation covariance)
      - log-likelihood
      - filter flags
    """

    def __init__(self):
        self._records: List[Dict[str, Any]] = []

    def record(
        self,
        t: int,
        innovation: np.ndarray,
        S_t: np.ndarray,
        loglik: float,
        flags: Dict[str, Any] | None = None,
    ):
        self._records.append({
            "t": int(t),
            "innovation": np.asarray(innovation, dtype=float),
            "S_t": np.asarray(S_t, dtype=float),
            "loglik": float(loglik),
            "flags": flags or {},
        })

    def get_all(self) -> List[Dict[str, Any]]:
        return list(self._records)

    def as_dict(self) -> Dict[str, Any]:
        return {"diagnostics": self.get_all()}
