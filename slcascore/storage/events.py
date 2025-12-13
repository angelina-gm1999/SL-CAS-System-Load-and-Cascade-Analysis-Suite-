from __future__ import annotations
import numpy as np
from typing import List, Dict, Any


class EventStorage:
    """
    Store per-step event outputs:
      - jump vector
      - intensity λ_t
      - collapse flags
      - arbitrary metadata
    """

    def __init__(self):
        self._records: List[Dict[str, Any]] = []

    def record(
        self,
        t: int,
        node_id: str,
        jump: np.ndarray,
        lambda_t: float,
        collapsed: bool,
        meta: Dict[str, Any] | None = None,
    ):
        self._records.append({
            "t": int(t),
            "node": node_id,
            "jump": np.asarray(jump, dtype=float),
            "lambda": float(lambda_t),
            "collapsed": bool(collapsed),
            "meta": meta or {},
        })

    def get_all(self) -> List[Dict[str, Any]]:
        return list(self._records)

    def filter_by_node(self, node_id: str) -> List[Dict[str, Any]]:
        return [r for r in self._records if r["node"] == node_id]

    def as_dict(self) -> Dict[str, Any]:
        return {"events": self.get_all()}
