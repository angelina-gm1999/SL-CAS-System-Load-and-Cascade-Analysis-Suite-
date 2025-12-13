from __future__ import annotations
import numpy as np
from typing import Dict, Any

from slcascore.filtering.state_v2 import FilterStateV2, build_index_map
from slcascore.filtering.ekf_v2 import ekf_predict_v2, ekf_update_v2


class FilteringEngineV2:
    """
    Minimal EKF layer for SL-CAS v2 (NodeState-based).
    """

    def __init__(
        self,
        nodes,
        measurement_models,
        dt=1.0,
        process_noise=1e-3,
    ):
        self.nodes = nodes
        self.models = measurement_models
        self.dt = float(dt)
        self.Q_scale = float(process_noise)

        # Build index mappings
        index_map, reverse = build_index_map(nodes)

        dim = len(reverse)

        self.fs = FilterStateV2(
            mean=self._nodes_to_vector(nodes, reverse),
            cov=np.eye(dim) * 0.1,
            index_map=index_map,
            reverse=reverse,
        )

    # --------------------------------------------------------
    # INTERNAL HELPERS
    # --------------------------------------------------------
    def _nodes_to_vector(self, nodes, reverse):
        arr = []
        for (nid, bucket) in reverse:
            layer, idx = bucket.split("_")
            idx = int(idx)
            ns = nodes[nid]
            val = getattr(ns, layer)[idx]
            arr.append(val)
        return np.array(arr, dtype=float)

    def _write_back(self):
        x = self.fs.mean
        for (nid, bucket), idx in self.fs.index_map.items():
            layer, bi = bucket.split("_")
            bi = int(bi)
            arr = getattr(self.nodes[nid], layer)
            arr[bi] = x[idx]

        # update SI + node status
        for nid, node in self.nodes.items():
            node.update_status()
            node.update_failure_memory()

    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------
    def predict(self, drift_fn, F):
        dim = self.fs.mean.size
        Q = np.eye(dim) * self.Q_scale

        self.fs = ekf_predict_v2(
            self.fs,
            drift_fn=drift_fn,
            F=F,
            Q=Q,
            dt=self.dt,
        )

    # --------------------------------------------------------
    # UPDATE
    # --------------------------------------------------------
    def update(self, observations: Dict[str, Dict[str, float]]):
        for nid, obs_dict in observations.items():
            model = self.models[nid]

            for kpi, value in obs_dict.items():
                ch = model.channels[kpi]
                val = model.apply(kpi, value)
                idx = self.fs.index_map[(nid, ch.bucket)]
                self.fs = ekf_update_v2(
                    self.fs,
                    obs_value=val,
                    obs_index=idx,
                    noise_var=ch.noise_var,
                )

        self._write_back()
