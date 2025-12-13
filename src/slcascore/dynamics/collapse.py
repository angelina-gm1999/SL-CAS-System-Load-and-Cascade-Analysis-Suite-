from __future__ import annotations
from typing import Dict, Any

from slcascore.state.node_state import NodeState


# ============================================================
# Collapse Mask (NodeState-based)
# ============================================================

def get_collapse_mask(node_states: Dict[str, NodeState]) -> Dict[str, bool]:
    """
    Returns a dict: node_id -> collapsed_flag
    """
    mask = {}
    for nid, ns in node_states.items():
        mask[nid] = (ns.node_status == "collapsed")
    return mask


# ============================================================
# Collapse-aware edge filtering
# ============================================================

def filter_edges_for_collapse(
    node_states: Dict[str, NodeState],
    edges: Dict[str, list],
) -> Dict[str, list]:
    """
    Remove or override edges from collapsed nodes.

    Input:
        edges : dict {to_node : [edge_dicts]}

    Returns:
        new_edges : same structure but collapsed nodes produce no output
    """
    collapsed = get_collapse_mask(node_states)
    new_edges: Dict[str, list] = {}

    for tgt, edge_list in edges.items():
        kept = []
        for e in edge_list:
            src = e["from"]
            if collapsed.get(src, False):
                # collapsed → we skip normal propagation for this edge
                # PM4 (collapse propagation) is handled in propagation engine
                continue
            kept.append(e)
        new_edges[tgt] = kept

    return new_edges


# ============================================================
# Collapse structural enforcement for future Jacobian work
# ============================================================

def apply_collapse_to_structural_metadata(
    node_states: Dict[str, NodeState],
    metadata_edges: list,
) -> list:
    """
    For Jacobian construction or structural operators.

    Removes edges whose source is collapsed.
    """
    collapsed = get_collapse_mask(node_states)
    out = []
    for ed in metadata_edges:
        src = ed["from"]
        if collapsed.get(src, False):
            continue
        out.append(ed)
    return out
