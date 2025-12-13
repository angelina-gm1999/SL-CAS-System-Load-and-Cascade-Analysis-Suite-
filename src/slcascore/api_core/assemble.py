from __future__ import annotations

from typing import Dict, Any, List
import numpy as np

from ..state.node_state import NodeState
from ..simulation.engine import SimulationEngine


def _normalize_raw_edges(edges: List[Any]) -> List[Dict[str, Any]]:
    """
    Accept edges as either dicts already shaped like:
      {"from": ..., "to": ..., "weight": ..., "propagation_mode": ..., ...}
    OR dataclass-ish objects with from_id/to_id style fields.

    Returns list[dict] in the canonical "raw edge" format used by SimulationLoop.
    """
    out: List[Dict[str, Any]] = []
    for e in edges or []:
        if isinstance(e, dict):
            if "from" not in e or "to" not in e:
                raise KeyError(f"Edge dict missing required keys: {e}")
            out.append(e)
            continue

        # fallback: try attribute-style
        src = getattr(e, "from_id", None) or getattr(e, "from_node", None) or getattr(e, "from_", None)
        tgt = getattr(e, "to_id", None) or getattr(e, "to_node", None) or getattr(e, "to", None)
        if src is None or tgt is None:
            raise TypeError(f"Edge object missing from/to fields: {e!r}")

        out.append(
            {
                "from": src,
                "to": tgt,
                "weight": getattr(e, "weight", 1.0),
                "weight_class": getattr(e, "weight_class", None),
                "propagation_mode": getattr(e, "mode", None) or getattr(e, "propagation_mode", None) or "PM1",
                "propagation_route": getattr(e, "propagation_route", None),
                "nonlinearity": getattr(e, "nonlinearity", None),
                "params": getattr(e, "params", None) or {},
            }
        )
    return out


def build_engine(bundle, run_config, rng: np.random.Generator):
    """
    Build a v2 SimulationEngine aligned with your PDF code.

    bundle is expected to carry (as in your project):
      - nodes: dict-like of node_id -> NodeSpec-ish (or placeholders)
      - edges: list of raw edge dicts OR EdgeSpec-ish objects
    Optional (if present, we use them; else we create safe defaults):
      - derived_order: dict node -> {index: name}
      - stress_order:  dict node -> {index: name}
      - history_windows: dict node -> window length
      - dt / noise_std (we use run_config.dt and a default noise_std)
    """

    # ------------------------------------------------------------
    # Nodes -> NodeState dict
    # ------------------------------------------------------------
    nodes: Dict[str, NodeState] = {}

    node_ids = []
    if hasattr(bundle, "nodes") and isinstance(bundle.nodes, dict):
        node_ids = list(bundle.nodes.keys())
    elif hasattr(bundle, "index_map") and isinstance(bundle.index_map, dict) and bundle.index_map:
        node_ids = list(bundle.index_map.keys())
    else:
        node_ids = []

    # If bundle provided nothing, fail loudly (system tests should provide nodes)
    if not node_ids:
        raise ValueError("Bundle contains no nodes. Provide bundle.nodes as a dict of node_id -> spec.")

    for nid in node_ids:
        spec = bundle.nodes.get(nid) if hasattr(bundle, "nodes") and isinstance(bundle.nodes, dict) else None

        # try to infer class from spec, else default to a valid threshold class
        node_class = None
        if spec is not None:
            node_class = getattr(spec, "node_class", None) or getattr(spec, "class_", None) or getattr(spec, "cls", None)
            if node_class is None and isinstance(spec, dict):
                node_class = spec.get("node_class") or spec.get("class")

        node_class = str(node_class) if node_class else "supply"  # must exist in THRESHOLDS

        # PDF NodeState signature: (node_class, base_dim, derived_dim, stress_dim, latent_dim)
        nodes[nid] = NodeState(
            node_class=node_class,
            base_dim=3,
            derived_dim=0,
            stress_dim=2,
            latent_dim=0,
        )

    # ------------------------------------------------------------
    # Raw edges
    # ------------------------------------------------------------
    raw_edges = _normalize_raw_edges(getattr(bundle, "edges", []) or [])

    # ------------------------------------------------------------
    # Orders + history windows (safe defaults)
    # ------------------------------------------------------------
    derived_order = getattr(bundle, "derived_order", None) or {nid: {} for nid in nodes}
    stress_order = getattr(bundle, "stress_order", None) or {nid: {} for nid in nodes}
    history_windows = getattr(bundle, "history_windows", None) or {nid: 5 for nid in nodes}

    # ------------------------------------------------------------
    # dt + noise
    # ------------------------------------------------------------
    dt = float(getattr(run_config, "dt", 1.0))
    noise_std = float(getattr(run_config, "noise_std", 0.01))

    # NOTE: SimulationEngine in your PDF doesn't use rng directly; it copies nodes and runs.
    # We accept rng here because your API expects it, but v2 path doesn't require it.
    _ = rng

    return SimulationEngine(
        nodes=nodes,
        raw_edges=raw_edges,
        derived_order=derived_order,
        stress_order=stress_order,
        history_windows=history_windows,
        dt=dt,
        noise_std=noise_std,
    )
