from __future__ import annotations
import numpy as np
from typing import Dict, Any


# ------------------------------------------------------------
# Threshold table for all 11 node classes
# ------------------------------------------------------------
THRESHOLDS = {
    "supply":       {"soft": 0.55, "hard": 0.75, "collapse": 0.90, "recovery": 0.45, "hysteresis": 0.15},
    "logistics":    {"soft": 0.50, "hard": 0.70, "collapse": 0.88, "recovery": 0.40, "hysteresis": 0.18},
    "production":   {"soft": 0.58, "hard": 0.78, "collapse": 0.92, "recovery": 0.43, "hysteresis": 0.22},
    "resource":     {"soft": 0.60, "hard": 0.80, "collapse": 0.93, "recovery": 0.50, "hysteresis": 0.20},
    "tech":         {"soft": 0.52, "hard": 0.74, "collapse": 0.89, "recovery": 0.47, "hysteresis": 0.17},
    "finance":      {"soft": 0.50, "hard": 0.72, "collapse": 0.90, "recovery": 0.46, "hysteresis": 0.18},
    "market":       {"soft": 0.48, "hard": 0.72, "collapse": 0.90, "recovery": 0.44, "hysteresis": 0.16},
    "sales":        {"soft": 0.50, "hard": 0.74, "collapse": 0.91, "recovery": 0.45, "hysteresis": 0.17},
    "management":   {"soft": 0.52, "hard": 0.71, "collapse": 0.88, "recovery": 0.41, "hysteresis": 0.15},
    "risk":         {"soft": 0.55, "hard": 0.77, "collapse": 0.93, "recovery": 0.50, "hysteresis": 0.23},
    "external":     {"soft": None, "hard": None, "collapse": None, "recovery": None, "hysteresis": None},
}


# ------------------------------------------------------------
# Node State Vector
# ------------------------------------------------------------
class NodeState:
    """
    Unified layered node state for one node.
    All scores are in [0,1].

    Layers:
        base:       raw → normalized metrics
        derived:    deterministic transforms
        stress:     volatility, acceleration etc.
        latent:     hidden states (e.g. intensities)

    Also holds:
        SI: stress index
        threshold_distance
        node_status: stable / strained / unstable / collapsed / recovering
        failure_memory: cumulative damage
    """

    def __init__(self, node_class: str, base_dim: int, derived_dim: int, stress_dim: int, latent_dim: int):
        self.node_class = node_class

        # Layer vectors
        self.base = np.zeros(base_dim, dtype=float)
        self.derived = np.zeros(derived_dim, dtype=float)
        self.stress = np.zeros(stress_dim, dtype=float)
        self.latent = np.zeros(latent_dim, dtype=float)

        # Diagnostics
        self.SI = 0.0
        self.threshold_distance = 1.0
        self.failure_memory = 0.0
        self.node_status = "stable"

    # ------------------------------------------------------------
    # Deep copy (required for simulation engine)
    # ------------------------------------------------------------
    def copy(self) -> "NodeState":
        """
        Return a deep copy of this NodeState.
        """
        new = NodeState(
            node_class=self.node_class,
            base_dim=self.base.size,
            derived_dim=self.derived.size,
            stress_dim=self.stress.size,
            latent_dim=self.latent.size,
        )

        new.base[:] = self.base[:]
        new.derived[:] = self.derived[:]
        new.stress[:] = self.stress[:]
        new.latent[:] = self.latent[:]

        new.SI = float(self.SI)
        new.threshold_distance = float(self.threshold_distance)
        new.failure_memory = float(self.failure_memory)
        new.node_status = str(self.node_status)

        return new

    # ------------------------------------------------------------
    # Status update logic (soft → hard → collapse → recovery)
    # ------------------------------------------------------------
    def update_status(self):
        th = THRESHOLDS[self.node_class]

        if self.node_class == "external":
            return self.node_status

        soft = th["soft"]
        hard = th["hard"]
        coll = th["collapse"]
        rec = th["recovery"]
        hyst = th["hysteresis"]

        SI = float(self.SI)

        # Collapse
        if SI >= coll:
            self.node_status = "collapsed"
            return self.node_status

        # Collapsed → recovering
        if self.node_status == "collapsed":
            if SI <= (hard - hyst):
                self.node_status = "recovering"
            return self.node_status

        # Recovering → stable
        if self.node_status == "recovering":
            if SI <= rec:
                self.node_status = "stable"
            return self.node_status

        # Normal transitions
        if SI < soft:
            self.node_status = "stable"
        elif SI < hard:
            self.node_status = "strained"
        else:
            self.node_status = "unstable"

        return self.node_status

    # ------------------------------------------------------------
    # Failure memory update
    # ------------------------------------------------------------
    def update_failure_memory(self, alpha: float = 0.05, beta: float = 0.02):
        """
        If collapsed: memory accumulates (damage).
        Else: memory decays.
        """
        if self.node_status == "collapsed":
            self.failure_memory += alpha * min(1.0, self.SI)
        else:
            self.failure_memory -= beta

        self.failure_memory = float(np.clip(self.failure_memory, 0.0, 1.0))
        return self.failure_memory

    # ------------------------------------------------------------
    # Attach SI from the outside
    # ------------------------------------------------------------
    def set_stress_index(self, SI: float):
        self.SI = float(SI)

        th = THRESHOLDS[self.node_class]
        if self.node_class != "external":
            self.threshold_distance = max(0.0, th["collapse"] - self.SI)
        else:
            self.threshold_distance = 1.0

        return self.threshold_distance

    # ------------------------------------------------------------
    # Convenience for debugging / logging
    # ------------------------------------------------------------
    def as_dict(self) -> Dict[str, Any]:
        return {
            "class": self.node_class,
            "SI": self.SI,
            "status": self.node_status,
            "memory": self.failure_memory,
            "threshold_distance": self.threshold_distance,
        }
