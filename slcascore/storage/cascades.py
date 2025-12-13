from __future__ import annotations
from typing import List, Dict, Any


class CascadeStorage:
    """
    Store cascade simulation results:
      - list of failed nodes per path
      - failure times
      - cascade severity levels
      - risk probabilities
    """

    def __init__(self):
        self._records: List[Dict[str, Any]] = []

    def record(
        self,
        path_id: int,
        failed_nodes: List[str],
        failure_times: Dict[str, int],
        severity: float,
    ):
        self._records.append({
            "path_id": int(path_id),
            "failed_nodes": list(failed_nodes),
            "failure_times": dict(failure_times),
            "severity": float(severity),
        })

    def get_all(self) -> List[Dict[str, Any]]:
        return list(self._records)

    def summarize_probabilities(self) -> Dict[str, float]:
        """
        Estimate P(node fails) across all paths.
        """
        counts = {}
        n = len(self._records)
        if n == 0:
            return {}

        for rec in self._records:
            for node in rec["failed_nodes"]:
                counts[node] = counts.get(node, 0) + 1

        return {k: v / n for k, v in counts.items()}

    def as_dict(self) -> Dict[str, Any]:
        return {
            "cascades": self.get_all(),
            "probabilities": self.summarize_probabilities(),
        }
