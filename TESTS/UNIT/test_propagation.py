from __future__ import annotations
import numpy as np
from typing import Dict, Any

from slcascore.state.node_state import NodeState
from slcascore.graph.interactions import resolve_route, resolve_weight_value
from slcascore.dynamics.nonlinearities import apply_nonlinearity


# ============================================================
# MAIN API
# ============================================================

def propagate_effects(node_states: Dict[str, NodeState],
                      edges: Dict[str, list],
                      dt: float = 1.0) -> Dict[str, Dict[str, float]]:
    """
    Returns per-node increments in CANONICAL buckets:
        { node_id: { "latency": x, "stress": y, ... } }
    """

    increments = {nid: {} for nid in node_states}

    for tgt, edge_list in edges.items():
        for edge in edge_list:

            src_id = edge["from"]
            src = node_states[src_id]
            tgt_state = node_states[tgt]

            # ---------------------------------------------------------
            # PM4 collapse handling
            # ---------------------------------------------------------
            if edge.get("propagation_mode") == "PM4" and src.node_status == "collapsed":
                spike = float(edge.get("collapse_spike", 1.0))
                increments[tgt]["stress"] = increments[tgt].get("stress", 0.0) + spike
                continue

            # ---------------------------------------------------------
            # Route resolution (canonical names)
            # ---------------------------------------------------------
            canon_src, canon_tgt = resolve_route(edge)

            if canon_src not in _canonical_names(src):
                continue

            # ---------------------------------------------------------
            # Read canonical source value
            # ---------------------------------------------------------
            src_value = _read_canonical_value(src, canon_src)

            # ---------------------------------------------------------
            # Weight & nonlinearity
            # ---------------------------------------------------------
            weight = resolve_weight_value(edge)
            nl = edge.get("nonlinearity")
            params = edge.get("params", {}) or {}

            if nl:
                src_value = apply_nonlinearity(nl, src_value, params)

            # CRITICAL FIX: include dt
            eff = weight * src_value * dt

            # ---------------------------------------------------------
            # Modifiers
            # ---------------------------------------------------------
            eff = _apply_modifiers(eff, src, tgt_state, edge, params)

            # ---------------------------------------------------------
            # Write into canonical bucket
            # ---------------------------------------------------------
            increments[tgt][canon_tgt] = increments[tgt].get(canon_tgt, 0.0) + eff

    return increments


# ============================================================
# CANONICAL BUCKETS
# ============================================================

def _canonical_names(node: NodeState):
    names = []
    if node.base.size > 0:
        names.append("load")
    if node.base.size > 1:
        names.append("latency")
    if node.base.size > 2:
        names.append("variance")
    names.append("stress")
    return names


def _read_canonical_value(node: NodeState, name: str) -> float:
    if name == "load":
        return float(node.base[0])
    if name == "latency":
        return float(node.base[1])
    if name == "variance":
        return float(node.base[2])
    if name == "stress":
        return float(node.stress.sum())
    return 0.0


# ============================================================
# MODIFIERS
# ============================================================

def _apply_modifiers(raw: float, src: NodeState, tgt: NodeState,
                     edge: Dict[str, Any], params: Dict[str, Any]) -> float:
    eff = raw

    inf = params.get("inference")
    if inf:
        eff *= float(inf.get("multiplier", 1.0))

    d = params.get("directionality_strength")
    if d:
        eff *= (1 + d * abs(src.SI - tgt.SI))

    sev = params.get("impact_scale")
    if sev:
        eff *= float(sev)

    acc = params.get("spread_strength")
    if acc:
        eff *= (1 + acc * float(src.stress.sum()))

    return eff
