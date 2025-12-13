from __future__ import annotations

import numpy as np
from typing import Dict, Any, List


def compute_node_severity(
    node_specs: List[Dict[str, Any]],
) -> np.ndarray:
    """
    Compute S_i for each node using:
        S_i = alpha * load_i + beta * degree_i + gamma * lag_mean_i

    node_specs: list of dicts with optional fields:
      - 'load' : float
      - 'degree' : float
      - 'lag_mean' : float
      - 'impact_severity': {alpha, beta, gamma}

    Returns:
      np.ndarray shape (n_nodes,)
    """

    n = len(node_specs)
    S = np.zeros(n, dtype=float)

    for i, spec in enumerate(node_specs):
        sev = spec.get("impact_severity", {})
        alpha = float(sev.get("alpha", 0.0))
        beta = float(sev.get("beta", 0.0))
        gamma = float(sev.get("gamma", 0.0))

        load = float(spec.get("load", 0.0))
        degree = float(spec.get("degree", 0.0))
        lag_mean = float(spec.get("lag_mean", 0.0))

        S[i] = alpha * load + beta * degree + gamma * lag_mean

    return S


def apply_impact_severity(
    A: np.ndarray,
    M_l: Dict[int, np.ndarray],
    edges: List[Dict[str, Any]],
    node_specs: List[Dict[str, Any]],
) -> None:
    """
    Apply severity scaling to A and M_l in-place.

    For each edge i -> j:
        weight *= (1 + S_i)

    Inputs:
      A, M_l   : operators (modified in place)
      edges    : list of edge dicts
      node_specs : list of node dicts containing severity values
    """

    S = compute_node_severity(node_specs)

    for e in edges:
        i = e["from_index"]
        j = e["to_index"]
        lag = int(e["lag"])

        multiplier = 1.0 + S[i]

        if lag == 0:
            A[j, i] *= multiplier
        else:
            if lag not in M_l:
                raise ValueError(f"lag {lag} missing in M_l")
            M_l[lag][j, i] *= multiplier
