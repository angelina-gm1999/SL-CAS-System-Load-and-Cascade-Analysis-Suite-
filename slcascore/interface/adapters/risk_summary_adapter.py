from __future__ import annotations
from typing import Dict, Any, List


def prepare_risk_summary(risk_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Convert unified risk map into a sorted UI-ready summary.

    Input:
      {node_id: {"score": float, "level": str}}

    Output:
      {
        "nodes": [
            {"id":..., "score":..., "level":...}
        ]
      }
    """

    out = []
    for node, info in risk_map.items():
        out.append({
            "id": node,
            "score": float(info.get("score", 0.0)),
            "level": info.get("level", "unknown"),
        })

    # Sort highest risk first
    out.sort(key=lambda x: x["score"], reverse=True)

    return {"nodes": out}
