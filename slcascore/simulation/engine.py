from __future__ import annotations
from typing import Dict, Any, List

from slcascore.state.node_state import NodeState
from slcascore.simulation.loop import SimulationLoop


class SimulationEngine:
    """
    High-level simulation API for SL-CAS v2.
    """

    def __init__(
        self,
        nodes: Dict[str, NodeState],
        raw_edges: List[Dict[str, Any]],
        derived_order: Dict[str, Dict[int, str]],
        stress_order: Dict[str, Dict[int, str]],
        history_windows: Dict[str, int],
        dt: float = 1.0,
        noise_std: float = 0.01,
    ):
        self.nodes = nodes
        self.raw_edges = raw_edges
        self.derived_order = derived_order
        self.stress_order = stress_order
        self.history_windows = history_windows
        self.dt = dt
        self.noise_std = noise_std

    def run_once(self, steps: int):
        loop = SimulationLoop(
            nodes={nid: ns.copy() for nid, ns in self.nodes.items()},
            raw_edges=self.raw_edges,
            derived_order=self.derived_order,
            stress_order=self.stress_order,
            history_windows=self.history_windows,
            dt=self.dt,
            noise_std=self.noise_std,
        )
        return loop.run(steps)

    def run_many(self, steps: int, n_paths: int):
        results = []
        for _ in range(n_paths):
            results.append(self.run_once(steps))
        return results
