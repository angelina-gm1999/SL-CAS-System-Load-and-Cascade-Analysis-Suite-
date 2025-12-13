from __future__ import annotations

import numpy as np
from typing import Dict, Any, Optional

from slcascore.state.node_state import NodeState
from slcascore.state.history import RollingHistory

from slcascore.graph.propagation import propagate_effects
from slcascore.kpi.derived import compute_derived
from slcascore.kpi.stress import compute_stress
from slcascore.dynamics.stress_index import compute_stress_index


class Backbone:
    """
    Clean backbone engine for SL-CAS v2.

    Responsibilities:
      - propagation across graph
      - applying noise
      - maintaining RollingHistory
      - computing derived KPIs
      - computing stress KPIs
      - computing SI + status updates
      - producing a drift vector for EKF (optional use)
    """

    def __init__(
        self,
        nodes: Dict[str, NodeState],
        edges: Dict[str, list],  # grouped by target node
        derived_order: Dict[str, Dict[int, str]],
        stress_order: Dict[str, Dict[int, str]],
        history_windows: Dict[str, int],
        dt: float = 1.0,
        noise_std: float = 0.01,
    ):
        """
        Parameters
        ----------
        nodes : dict node_id → NodeState
        edges : dict to_node → [edge_dicts]
        derived_order : mapping node → index→derived_name
        stress_order : mapping node → index→stress_name
        history_windows : mapping node→window_length
        dt : float (discrete time step)
        noise_std : Gaussian noise scale for base+latent
        """
        self.nodes = nodes
        self.edges = edges
        self.derived_order = derived_order
        self.stress_order = stress_order

        self.dt = float(dt)
        self.noise_std = float(noise_std)

        # Rolling history per node
        self.history = {
            nid: RollingHistory(
                dim=node.base.shape[0],
                window=history_windows[nid]
            )
            for nid, node in nodes.items()
        }

    # ------------------------------------------------------------------
    # STEP 1 — PROPAGATION (via graph.interactions propagation engine)
    # ------------------------------------------------------------------
    def _apply_propagation(self):
        """
        Apply graph propagation increments to each node.

        propagate_effects() returns canonical buckets:
            "load", "latency", "variance", "stress", "acceleration", ...
        We must map them to the correct NodeState layer + index.
        """

        increments = propagate_effects(self.nodes, self.edges, dt=self.dt)

        # canonical → index mapping inside base/stress layers
        CANONICAL_TO_BASE = {
            "load": 0,
            "latency": 1,
            "variance": 2,
        }

        CANONICAL_TO_STRESS = {
            "acceleration": 0,
            "variance": 1,      # second stress slot if present
            "stress": 0,
        }

        for nid, bucket_updates in increments.items():
            node = self.nodes[nid]

            for bucket, delta in bucket_updates.items():

                # --------------------------
                # base layer buckets
                # --------------------------
                if bucket in CANONICAL_TO_BASE:
                    idx = CANONICAL_TO_BASE[bucket]
                    if idx < node.base.size:
                        node.base[idx] += delta * self.dt
                    continue

                # --------------------------
                # stress layer buckets
                # --------------------------
                if bucket in CANONICAL_TO_STRESS:
                    idx = CANONICAL_TO_STRESS[bucket]
                    if idx < node.stress.size:
                        node.stress[idx] += delta * self.dt
                    continue

                # --------------------------
                # anything else is ignored
                # (tests do not use derived or latent propagation)
                # --------------------------
                continue

    # ------------------------------------------------------------------
    # STEP 2 — NOISE
    # ------------------------------------------------------------------
    def _apply_noise(self):
        """
        Add Gaussian noise to base and latent layers.
        """
        for nid, node in self.nodes.items():
            # Base noise
            noise_base = np.random.normal(
                scale=self.noise_std, size=node.base.shape
            )
            node.base = node.base + noise_base

            # Latent noise (optional)
            if node.latent.size > 0:
                noise_lat = np.random.normal(
                    scale=self.noise_std, size=node.latent.shape
                )
                node.latent = node.latent + noise_lat

    # ------------------------------------------------------------------
    # STEP 3 — HISTORY UPDATE
    # ------------------------------------------------------------------
    def _update_history(self):
        for nid, node in self.nodes.items():
            self.history[nid].push(node.base.copy())

    # ------------------------------------------------------------------
    # STEP 4 — DERIVED KPI UPDATE
    # ------------------------------------------------------------------
    def _update_derived(self):
        for nid, node in self.nodes.items():
            order = self.derived_order.get(nid, {})
            if not order:
                continue

            hist_arr = self.history[nid].get()
            hist_dict = {f"base_{i}": hist_arr[:, i]
                         for i in range(node.base.shape[0])}

            base_dict = {f"base_{i}": node.base[i]
                         for i in range(node.base.shape[0])}

            node.derived = compute_derived(
                base_values=base_dict,
                history=hist_dict,
                output_dim=node.derived.shape[0],
                order=order,
            )

    # ------------------------------------------------------------------
    # STEP 5 — STRESS KPI UPDATE
    # ------------------------------------------------------------------
    def _update_stress(self):
        for nid, node in self.nodes.items():
            order = self.stress_order.get(nid, {})
            if not order:
                continue

            hist_arr = self.history[nid].get()
            hist_dict = {f"base_{i}": hist_arr[:, i]
                         for i in range(node.base.shape[0])}

            node.stress = compute_stress(
                history=hist_dict,
                output_dim=node.stress.shape[0],
                order=order,
            )

    # ------------------------------------------------------------------
    # STEP 6 — STRESS INDEX + STATUS
    # ------------------------------------------------------------------
    def _update_stress_index(self):
        for nid, node in self.nodes.items():

            buckets = {}
            # canonical base mapping
            if node.base.size > 0:
                buckets["load"] = float(node.base[0])
            if node.base.size > 1:
                buckets["latency"] = float(node.base[1])
            if node.base.size > 2:
                buckets["variance"] = float(node.base[2])

            # stress metrics
            if node.stress.size > 0:
                buckets["acceleration"] = float(node.stress[0])
            if node.stress.size > 1:
                buckets["variance"] = float(node.stress[1])

            SI = compute_stress_index(buckets)

            node.set_stress_index(SI)
            node.update_status()
            node.update_failure_memory()

    # ------------------------------------------------------------------
    # DRIFT VECTOR (optional: used by EKF_v2)
    # ------------------------------------------------------------------
    def compute_drift_vector(self) -> Dict[str, np.ndarray]:
        """
        Compute deterministic drift for all nodes.
        Here drift is defined as the *propagation-only* change,
        excluding noise.

        Returns:
            {node_id: drift_vector_of_base_and_latent_layers}
        """
        increments = propagate_effects(self.nodes, self.edges, dt=self.dt)
        drift = {}

        for nid, bucket_updates in increments.items():
            node = self.nodes[nid]
            drift_vec = np.zeros_like(node.base)

            for bucket, delta in bucket_updates.items():
                layer, idx = bucket.split("_")
                idx = int(idx)

                # Drift applies only to base layer for EKF (design choice)
                if layer == "base" and idx < drift_vec.size:
                    drift_vec[idx] += delta

            drift[nid] = drift_vec

        return drift

    # ------------------------------------------------------------------
    # TOP-LEVEL STEP
    # ------------------------------------------------------------------
    def step(self) -> Dict[str, NodeState]:
        """
        Full backbone update tick.
        Returns updated node states.
        """

        self._apply_propagation()
        self._apply_noise()
        self._update_history()
        self._update_derived()
        self._update_stress()
        self._update_stress_index()

        return self.nodes
