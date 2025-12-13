from __future__ import annotations
from typing import Dict, Any, List, Tuple


def prepare_cascade_graph(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert cascade simulation results into a graph format.

    Expected keys:
      result["edges"] : list of (source, target)
      result["activated_nodes"] : list[str]
      result["levels"] : dict[node, level]

    Output:
    {
       "nodes": [{"id":..., "level":..., "activated":...}],
       "edges": [{"source":..., "target":...}]
    }
    """

    edges = result.get("edges", [])
    activated = set(result.get("activated_nodes", []))
    levels = result.get("levels", {})

    # Build unique nodes
    nodes = set()
    for a, b in edges:
        nodes.add(a)
        nodes.add(b)

    node_list = []
    for n in sorted(nodes):
        node_list.append({
            "id": n,
            "activated": n in activated,
            "level": int(levels.get(n, 0)),
        })

    edge_list = [{"source": a, "target": b} for a, b in edges]

    return {
        "nodes": node_list,
        "edges": edge_list,
    }
