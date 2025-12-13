from __future__ import annotations
from typing import List, Dict
import numpy as np

from slcascore.state.node_state import NodeState


def extract_node_metric_path(
    trajectory: List[Dict[str, NodeState]],
    node_id: str,
    bucket: str,
) -> np.ndarray:
    out = []
    for snap in trajectory:
        ns = snap[node_id]
        if bucket.startswith("base_"):
            idx = int(bucket.split("_")[1])
            out.append(float(ns.base[idx]))
        elif bucket.startswith("latent_"):
            idx = int(bucket.split("_")[1])
            out.append(float(ns.latent[idx]))
        elif bucket.startswith("stress_"):
            idx = int(bucket.split("_")[1])
            out.append(float(ns.stress[idx]))
        elif bucket == "SI":
            out.append(float(ns.SI))
        else:
            raise KeyError(f"Unknown bucket '{bucket}'")
    return np.array(out)


def extract_collapse_times(trajectory: List[Dict[str, NodeState]]):
    collapse_times = {}
    T = len(trajectory)

    for nid in trajectory[0].keys():
        collapse_times[nid] = None
        for t in range(T):
            if trajectory[t][nid].node_status == "collapsed":
                collapse_times[nid] = t
                break

    return collapse_times
