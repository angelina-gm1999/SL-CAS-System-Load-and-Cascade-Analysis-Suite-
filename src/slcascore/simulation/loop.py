from __future__ import annotations
import numpy as np
from typing import Dict, Any, List

from slcascore.state.node_state import NodeState
from slcascore.dynamics.backbone import Backbone


class SimulationLoop:
    """
    SL-CAS v2 simulation orchestrator.

    IMPORTANT:
    - Nodes are mutated over all steps (no resetting).
    - Raw edges are used directly (no structural operator transforms).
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
        # Nodes are provided from SimulationEngine (already deep-copied ONCE)
        self.nodes = nodes

        # -----------------------------------------------------
        # Group RAW edges by target node
        # -----------------------------------------------------
        edges_by_target: Dict[str, List[Dict[str, Any]]] = {}
        for e in raw_edges:
            tgt = e["to"]
            edges_by_target.setdefault(tgt, []).append(e)

        self.edges = edges_by_target

        # -----------------------------------------------------
        # Backbone with raw propagation edges
        # -----------------------------------------------------
        self.backbone = Backbone(
            nodes=self.nodes,
            edges=self.edges,
            derived_order=derived_order,
            stress_order=stress_order,
            history_windows=history_windows,
            dt=dt,
            noise_std=noise_std,
        )

        # trajectory stores snapshots of all nodes each tick
        self.trajectory: List[Dict[str, NodeState]] = []

    # ---------------------------------------------------------
    # Snapshot current node states (deep copy each NodeState)
    # ---------------------------------------------------------
    def _snapshot(self):
        snap = {}
        for nid, ns in self.nodes.items():
            snap[nid] = ns.copy()   # safe deep clone of all layers
        self.trajectory.append(snap)

    # ---------------------------------------------------------
    # Run simulation for N steps
    # ---------------------------------------------------------
    def run(self, steps: int):
        for _ in range(steps):
            self.backbone.step()   # MUTATES node states
            self._snapshot()       # store snapshot after mutation
        return self.trajectory
