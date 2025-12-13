from __future__ import annotations

import numpy as np
from typing import Dict, Any, List


def apply_spread_acceleration(
    A: np.ndarray,
    M_l: Dict[int, np.ndarray],
    edges: List[Dict[str, Any]],
    state: np.ndarray,
) -> None:
    """
    Apply spread acceleration:
        weight *= (1 + mu * s_i)

    Where:
        s_i = state at source index i
        mu = per-edge spread coefficient (default 0)

    This modifies A and M_l in-place.

    Notes:
    - Must be applied AFTER:
         build_operators
         apply_inference
         apply_directionality_bias
    - Executed each time-step (because depends on state).
    """

    for e in edges:
        i = e["from_index"]
        j = e["to_index"]
        lag = int(e["lag"])

        mu = float(e.get("spread_acceleration", 0.0))
        if mu == 0.0:
            continue

        s_i = float(state[i])
        multiplier = 1.0 + mu * s_i

        if lag == 0:
            A[j, i] *= multiplier
        else:
            if lag not in M_l:
                raise ValueError(f"lag {lag} missing in M_l")
            M_l[lag][j, i] *= multiplier
