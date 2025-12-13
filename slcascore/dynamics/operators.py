from __future__ import annotations

from typing import Dict, List, Any
from dataclasses import dataclass

from slcascore.graph.interactions import (
    resolve_weight_value,
    resolve_route,
)


@dataclass
class StructuralEdge:
    """
    Clean metadata representation of an edge for SL-CAS v2.

    This contains ONLY static metadata used for:
      • propagation engine
      • collapse filtering
      • Jacobian estimation
    """
    from_node: str
    to_node: str

    weight: float
    src_bucket: str
    tgt_bucket: str

    params: Dict[str, Any]

    def as_dict(self):
        """Return a dict representation for engine compatibility."""
        return {
            "from": self.from_node,
            "to": self.to_node,
            "weight": self.weight,
            "src_bucket": self.src_bucket,
            "tgt_bucket": self.tgt_bucket,
            "params": self.params,
        }


# ============================================================
# Operator Builder — Metadata Only
# ============================================================

def build_structural_operators(
    raw_edges: List[Dict[str, Any]],
    weight_table: Dict[str, float] | None = None,
) -> List[StructuralEdge]:
    """
    Transform raw ontology edges into StructuralEdge metadata.

    raw_edges format (ontology-defined):
        [
            {
                "from": "A",
                "to": "B",
                "weight": 0.5 OR None,
                "weight_class": "W3" OR None,
                "propagation_mode": "PM1",
                "propagation_route": "load_to_latency" (optional),
                "params": {...}
            },
            ...
        ]

    Returns:
        List[StructuralEdge]
    """

    structural_edges: List[StructuralEdge] = []

    for e in raw_edges:
        src = str(e.get("from"))
        tgt = str(e.get("to"))

        if src is None or tgt is None:
            raise ValueError(f"Edge missing 'from' or 'to': {e}")

        params = e.get("params", {}) or {}

        # resolve weight
        weight = resolve_weight_value(e, weight_table)

        # resolve propagation route
        src_bucket, tgt_bucket = resolve_route(e)

        structural_edges.append(
            StructuralEdge(
                from_node=src,
                to_node=tgt,
                weight=weight,
                src_bucket=src_bucket,
                tgt_bucket=tgt_bucket,
                params=params,
            )
        )

    return structural_edges


# ============================================================
# Grouping into {to_node: [edge_dicts]}
# ============================================================

def group_edges_by_target(
    edges: List[StructuralEdge],
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Convert list of StructuralEdge → dict of {to_node → list of edge dicts}.

    This format is consumed by the propagation engine.
    """
    grouped: Dict[str, List[Dict[str, Any]]] = {}

    for e in edges:
        tgt = e.to_node
        if tgt not in grouped:
            grouped[tgt] = []
        grouped[tgt].append(e.as_dict())

    return grouped
