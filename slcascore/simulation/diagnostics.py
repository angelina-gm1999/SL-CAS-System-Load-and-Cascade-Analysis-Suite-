from __future__ import annotations
from typing import Dict, Any, List
import numpy as np


def compute_path_statistics(states: np.ndarray) -> Dict[str, Any]:
    """
    Basic stats for a simulated path.
    """
    return {
        "mean": np.mean(states, axis=0),
        "std": np.std(states, axis=0),
        "max": np.max(states, axis=0),
    }


def cascade_probability_table(results) -> Dict[str, float]:
    """
    Summarize probability of each node failing across many paths.
    """
    counts = {}
    total = len(results)

    for (out, _) in results:
        for node in out["failures"]:
            counts[node] = counts.get(node, 0) + 1

    return {node: c / total for node, c in counts.items()}
