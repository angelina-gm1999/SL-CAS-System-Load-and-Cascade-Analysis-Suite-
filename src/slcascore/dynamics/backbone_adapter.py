from __future__ import annotations

import numpy as np
from typing import Dict, Any

from slcascore.dynamics.backbone import Backbone
from slcascore.state.node_state import NodeState  # <-- correct module per your PDF


class BackboneAdapter:
    """
    Adapter that makes the v2 Backbone usable by code that expects
    a simpler "step + vector-ish" interface.

    This does NOT change Backbone.
    It just provides a thin wrapper around node state dicts.
    """

    def __init__(
        self,
        backbone: Backbone,
        nodes: Dict[str, NodeState],
    ):
        self.backbone = backbone
        self.nodes = nodes

    def step(self) -> Dict[str, NodeState]:
        """
        Advance backbone by one tick and return mutated node states.
        """
        return self.backbone.step()

    def get_base_matrix(self) -> Dict[str, np.ndarray]:
        """
        Convenience: returns node_id -> base vector snapshot.
        """
        return {nid: ns.base.copy() for nid, ns in self.nodes.items()}

    def as_dict(self) -> Dict[str, Any]:
        return {
            "n_nodes": len(self.nodes),
            "node_ids": list(self.nodes.keys()),
        }
