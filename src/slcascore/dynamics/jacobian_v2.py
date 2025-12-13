from __future__ import annotations
import numpy as np
from typing import Dict, List, Tuple, Any

from slcascore.state.node_state import NodeState
from slcascore.graph.interactions import resolve_route, resolve_weight_value
from slcascore.graph.propagation import apply_nonlinearity


# ============================================================================
# INDEX BUILDER — maps (node_id, bucket_name) -> flat index
# ============================================================================

def build_state_index(
    nodes: Dict[str, NodeState]
) -> Tuple[Dict[Tuple[str, str], int], List[Tuple[str, str]]]:
    """
    Build consistent state indexing for Jacobian:
      base_0 ... base_n
      latent_0 ... latent_m

    Returns:
        index_map[(node, bucket)] = index
        reverse_list[index] = (node, bucket)
    """
    idx = 0
    index_map = {}
    reverse = []

    for nid, ns in nodes.items():

        # BASE
        for b in range(ns.base.size):
            bucket = f"base_{b}"
            index_map[(nid, bucket)] = idx
            reverse.append((nid, bucket))
            idx += 1

        # LATENT
        for l in range(ns.latent.size):
            bucket = f"latent_{l}"
            index_map[(nid, bucket)] = idx
            reverse.append((nid, bucket))
            idx += 1

    return index_map, reverse


# ============================================================================
# LOCAL UTILITY: map canonical bucket name → "base_i"
# ============================================================================

def _canonical_bucket_map(node: NodeState) -> Dict[str, str]:
    """
    Convert canonical bucket names into actual base_x or latent_x names.
    Known canonical base buckets:
        load -> base_0
        latency -> base_1
        variance -> base_2
    """

    mapping = {}

    canonical = ["load", "latency", "variance"]

    # map load/latency/variance to base indices
    for i, name in enumerate(canonical):
        if i < node.base.size:
            mapping[name] = f"base_{i}"

    # latent passthrough
    for i in range(node.latent.size):
        mapping[f"latent_{i}"] = f"latent_{i}"

    return mapping


# ============================================================================
# EDGE PARTIAL DERIVATIVE
# ============================================================================

def edge_partial_derivative(
    src: NodeState,
    tgt: NodeState,
    edge: Dict[str, Any],
) -> Tuple[str, str, float]:
    """
    Compute ∂(tgt_bucket) / ∂(src_bucket) from a single structural edge.

    Returns:
        (src_bucket_name, tgt_bucket_name, derivative_value)
    """

    # --------------------------------------
    # 1. Bucket routing (canonical names)
    # --------------------------------------
    src_bucket, tgt_bucket = resolve_route(edge)

    # --------------------------------------
    # 2. Collapsed → no derivative
    # --------------------------------------
    if src.node_status == "collapsed":
        return src_bucket, tgt_bucket, 0.0

    # --------------------------------------
    # 3. Read source variable value
    # --------------------------------------
    if hasattr(src, src_bucket):
        src_val = float(getattr(src, src_bucket))
    else:
        # canonical buckets not in NodeState attributes
        src_val = 0.0

    # --------------------------------------
    # 4. Weight
    # --------------------------------------
    w = resolve_weight_value(edge)

    # --------------------------------------
    # 5. Nonlinearity derivative
    # --------------------------------------
    nl_type = edge.get("nonlinearity")
    params = edge.get("params", {}) or {}

    if nl_type:
        eps = 1e-6
        y1 = apply_nonlinearity(nl_type, src_val + eps, params)
        y0 = apply_nonlinearity(nl_type, src_val, params)
        dnl = (y1 - y0) / eps
    else:
        dnl = 1.0

    # --------------------------------------
    # 6. Optional symbolic modifiers
    # --------------------------------------
    mult = 1.0

    # inference
    inf = params.get("inference")
    if inf:
        mult *= float(inf.get("multiplier", 1.0))

    # directionality (SI-based)
    d = params.get("directionality_strength")
    if d:
        delta_SI = abs(src.SI - tgt.SI)
        mult *= (1.0 + d * delta_SI)

    # severity
    sev = params.get("impact_scale")
    if sev:
        mult *= float(sev)

    # spread accel
    acc = params.get("spread_strength")
    if acc:
        mult *= (1.0 + acc * float(src.stress.sum()))

    # --------------------------------------
    # 7. Final derivative
    # --------------------------------------
    dFdx = w * dnl * mult

    return src_bucket, tgt_bucket, dFdx


# ============================================================================
# FULL JACOBIAN CONSTRUCTION
# ============================================================================

def compute_jacobian(
    nodes: Dict[str, NodeState],
    structural_edges: List[Dict[str, Any]],
) -> np.ndarray:
    """
    Build Jacobian over base + latent layers.

    structural_edges must contain:
        {
            "from": node_id
            "to": node_id
            "weight": float
            "propagation_mode": string
            "propagation_route": optional string
            "params": optional    dict
        }
    """

    index_map, reverse = build_state_index(nodes)
    dim = len(reverse)
    J = np.zeros((dim, dim), dtype=float)

    # --------------------------------------
    # Loop over edges
    # --------------------------------------
    for e in structural_edges:
        src_id = e["from"]
        tgt_id = e["to"]

        src_state = nodes[src_id]
        tgt_state = nodes[tgt_id]

        # local derivative
        src_b, tgt_b, dFdx = edge_partial_derivative(src_state, tgt_state, e)

        # canonical bucket → actual base_x name
        src_map = _canonical_bucket_map(src_state)
        tgt_map = _canonical_bucket_map(tgt_state)

        real_src = src_map.get(src_b, src_b)
        real_tgt = tgt_map.get(tgt_b, tgt_b)

        src_key = (src_id, real_src)
        tgt_key = (tgt_id, real_tgt)

        # skip if buckets not present in index
        if src_key not in index_map or tgt_key not in index_map:
            continue

        row = index_map[tgt_key]
        col = index_map[src_key]

        J[row, col] += dFdx

    return J
