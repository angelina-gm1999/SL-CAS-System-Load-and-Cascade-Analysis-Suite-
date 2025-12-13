from __future__ import annotations
import numpy as np
from typing import Dict, Any

from slcascore.state.node_state import NodeState
from slcascore.graph.interactions import resolve_weight_value, resolve_route
from slcascore.dynamics.nonlinearities import *


# ============================================================
# MAIN PROPAGATION ENGINE
# ============================================================

def propagate_effects(
    node_states: Dict[str, NodeState],
    edges: Dict[str, list],
    dt: float = 1.0,
) -> Dict[str, Dict[str, float]]:
    """
    Returns canonical increments per target:

        increments[node_id][canonical_bucket] = delta

    canonical buckets:
        load, latency, variance, stress
    """

    increments: Dict[str, Dict[str, float]] = {nid: {} for nid in node_states}

    for tgt_node, edge_list in edges.items():
        for edge in edge_list:

            src_id = edge["from"]
            params = edge.get("params", {}) or {}

            src: NodeState = node_states[src_id]
            tgt: NodeState = node_states[tgt_node]

            # --------------------------------------------------
            # PM4: collapse propagation handled here
            # --------------------------------------------------
            if src.node_status == "collapsed" and (edge.get("propagation_mode") == "PM4"):
                _handle_collapse(increments[tgt_node], edge)
                continue

            # --------------------------------------------------
            # resolve canonical route
            # --------------------------------------------------
            canon_src, canon_tgt = resolve_route(edge)

            # ensure canonical buckets are recognized
            if canon_src not in _canonical_names(src):
                continue
            if canon_tgt not in _canonical_names(tgt):
                continue

            # --------------------------------------------------
            # read source value via canonical mapping
            # --------------------------------------------------
            src_value = _read_canonical_value(src, canon_src)

            # --------------------------------------------------
            # weight + nonlinearity
            # --------------------------------------------------
            weight = resolve_weight_value(edge)
            nl = edge.get("nonlinearity")

            if nl:
                src_value = apply_nonlinearity(nl, src_value, params)

            eff = weight * src_value

            # --------------------------------------------------
            # modifiers (inference, severity, directionality, spread)
            # --------------------------------------------------
            eff = _apply_modifiers(eff, src, tgt, edge, params)

            # --------------------------------------------------
            # accumulate using canonical bucket name
            # --------------------------------------------------
            increments[tgt_node][canon_tgt] = increments[tgt_node].get(canon_tgt, 0.0) + eff

    return increments


# ============================================================
# CANONICAL BUCKET RESOLUTION
# ============================================================

def _canonical_names(node: NodeState):
    """
    Return canonical buckets available in this node.
    Handles cases where node.stress is improperly scalar.
    """

    names = []

    # base buckets
    if hasattr(node, "base") and isinstance(node.base, np.ndarray):
        if node.base.size > 0:
            names.append("load")
        if node.base.size > 1:
            names.append("latency")
        if node.base.size > 2:
            names.append("variance")

    # stress bucket (robust to scalar)
    stress = getattr(node, "stress", None)

    if isinstance(stress, np.ndarray):
        if stress.size > 0:
            names.append("stress")
    else:
        # scalar fallback → treat as a single stress bucket
        names.append("stress")

    return names


def _read_canonical_value(node: NodeState, name: str) -> float:
    """
    Map canonical bucket -> node arrays.
    """
    if name == "load":
        return float(node.base[0])
    if name == "latency":
        return float(node.base[1])
    if name == "variance":
        return float(node.base[2])
    if name == "stress":
        s = node.stress
        if isinstance(s, np.ndarray):
            return float(s[0])
        return float(s)  # scalar fallback

    return 0.0


# ============================================================
# NONLINEARITY WRAPPER
# ============================================================

def apply_nonlinearity(nl_type: str, x: float, params: Dict[str, Any]) -> float:
    nl = nl_type.lower()

    if nl == "linear":
        return x
    if nl == "tanh":
        return float(np.tanh(x))
    if nl == "softplus":
        return float(np.log1p(np.exp(x)))
    if nl == "piecewise":
        thr = params.get("thresh", 0.0)
        low_s = params.get("low_slope", 0.1)
        high_s = params.get("high_slope", 1.0)
        return float(low_s * x if x < thr else high_s * x)

    return x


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

    accel = params.get("spread_strength")
    if accel:
        eff *= (1 + accel * float(src.stress.sum()))

    return eff


# ============================================================
# COLLAPSE PROPAGATION (PM4)
# ============================================================

def _handle_collapse(bucket_accum: Dict[str, float], edge: Dict[str, Any]):
    """
    PM4 produces a spike into canonical 'stress'
    """
    spike = float(edge.get("collapse_spike", 1.0))
    bucket_accum["stress"] = bucket_accum.get("stress", 0.0) + spike
