from __future__ import annotations
from typing import Dict, Any, List, Tuple


def prepare_heatmap(stress_map: Dict[str, float]) -> Dict[str, Any]:
    """
    Convert {node_id: value} into a heatmap-ready structure.

    Output:
    {
        "labels": [...],
        "values": [...],
    }
    """
    if not isinstance(stress_map, dict):
        raise TypeError("stress_map must be a dict")

    labels = list(stress_map.keys())
    values = [float(stress_map[k]) for k in labels]

    return {
        "labels": labels,
        "values": values,
    }
