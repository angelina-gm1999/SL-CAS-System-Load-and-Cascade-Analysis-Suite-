from __future__ import annotations

import numpy as np
from typing import Dict, Any, List


def apply_directionality_bias(
    A: np.ndarray,
    M_l: Dict[int, np.ndarray],
    edges: List[Dict[str, Any]],
) -> None:
    """
    Apply directionality bias to A and M_l in-place.

    Formula:
        D_ij = |M_ij - M_ji| / (|M_ij| + |M_ji|)   if denom > 0
        else 0

    Then:
        weight *= (1 + strength * D_ij)

    Each edge may include:
      "directionality_strength": float   (default 0)

    This operation must run AFTER:
      - build_operators()
      - apply_inference()
    """

    # ==== Instantaneous edges lookup ====
    inst_map = {}
    for e in edges:
        if e["lag"] == 0:
            inst_map[(e["from_index"], e["to_index"])] = e

    # ==== Lagged edges lookup ====
    lagged_map = {}
    for e in edges:
        if e["lag"] > 0:
            lag = e["lag"]
            lagged_map.setdefault(lag, {})
            lagged_map[lag][(e["from_index"], e["to_index"])] = e

    # ==== Apply directionality to A ====
    for (i, j), e in inst_map.items():
        strength = float(e.get("directionality_strength", 0.0))
        if strength == 0:
            continue

        w_ij = A[j, i]
        w_ji = A[i, j]

        denom = abs(w_ij) + abs(w_ji)
        D = abs(w_ij - w_ji) / denom if denom > 0 else 0.0

        A[j, i] *= (1.0 + strength * D)

    # ==== Apply directionality to each lag matrix ====
    for lag, edgemap in lagged_map.items():
        M = M_l[lag]
        for (i, j), e in edgemap.items():
            strength = float(e.get("directionality_strength", 0.0))
            if strength == 0:
                continue

            w_ij = M[j, i]
            w_ji = M[i, j]

            denom = abs(w_ij) + abs(w_ji)
            D = abs(w_ij - w_ji) / denom if denom > 0 else 0.0

            M[j, i] *= (1.0 + strength * D)
