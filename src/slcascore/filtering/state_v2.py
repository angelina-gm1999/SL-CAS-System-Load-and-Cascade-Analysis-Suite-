from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple

from slcascore.state.node_state import NodeState


def build_index_map(nodes: Dict[str, NodeState]):
    """
    Build a flat indexing over all node buckets:

    (node_id, "base_0") → idx
    (node_id, "derived_1") → idx
    (node_id, "stress_0") → idx
    (node_id, "latent_2") → idx

    Returns:
        index_map: dict[(node, bucket)] = idx
        reverse_list: list[(node, bucket)]
    """
    mapping = {}
    reverse = []
    idx = 0

    for nid, ns in nodes.items():
        # base
        for i in range(ns.base.size):
            bname = f"base_{i}"
            mapping[(nid, bname)] = idx
            reverse.append((nid, bname))
            idx += 1

        # derived
        for i in range(ns.derived.size):
            bname = f"derived_{i}"
            mapping[(nid, bname)] = idx
            reverse.append((nid, bname))
            idx += 1

        # stress
        for i in range(ns.stress.size):
            bname = f"stress_{i}"
            mapping[(nid, bname)] = idx
            reverse.append((nid, bname))
            idx += 1

        # latent
        for i in range(ns.latent.size):
            bname = f"latent_{i}"
            mapping[(nid, bname)] = idx
            reverse.append((nid, bname))
            idx += 1

    return mapping, reverse


@dataclass
class FilterStateV2:
    """
    Clean EKF state for SL-CAS v2.

    mean: flat vector of shape (N,)
    cov: (N,N)
    index_map: {(node, bucket): idx}
    reverse: list in index order
    """
    mean: np.ndarray
    cov: np.ndarray
    index_map: Dict[Tuple[str, str], int]
    reverse: list

    def copy(self):
        return FilterStateV2(
            mean=self.mean.copy(),
            cov=self.cov.copy(),
            index_map=self.index_map.copy(),
            reverse=self.reverse.copy()
        )
