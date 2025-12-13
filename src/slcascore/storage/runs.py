from __future__ import annotations
import time
from typing import Dict, Any


class RunRegistry:
    """
    Minimal run registry for:
      - run_id
      - timestamps
      - config versions
      - metadata
      - paths to stored artifacts
    """

    def __init__(self):
        self._runs: Dict[str, Dict[str, Any]] = {}

    def register_run(
        self,
        run_id: str,
        config_versions: Dict[str, str],
        metadata: Dict[str, Any] | None = None,
    ):
        self._runs[run_id] = {
            "run_id": run_id,
            "created_at": time.time(),
            "config_versions": dict(config_versions),
            "metadata": metadata or {},
            "artifacts": {},
        }

    def add_artifact(self, run_id: str, name: str, data: Any):
        if run_id not in self._runs:
            raise KeyError(f"Run '{run_id}' not registered.")

        self._runs[run_id]["artifacts"][name] = data

    def get_run(self, run_id: str) -> Dict[str, Any]:
        if run_id not in self._runs:
            raise KeyError(f"Run '{run_id}' not registered.")
        return self._runs[run_id]

    def all_runs(self) -> Dict[str, Dict[str, Any]]:
        return dict(self._runs)
