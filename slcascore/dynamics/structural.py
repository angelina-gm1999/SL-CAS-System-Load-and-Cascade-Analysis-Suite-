from __future__ import annotations

import numpy as np
from typing import Dict, Any, List


# Default multipliers for structural levels 1..5
DEFAULT_STRUCT_MULT = {
    1: 1.0,
    2: 1.1,
    3: 1.25,
    4: 1.5,
    5: 2.0,
}


def apply_structural_levels(
    A: np.ndarray,
    M_l: Dict[int, np.ndarray],
    edges: List[Dict[str, Any]],
    structural_multipliers: Dict[int, float] = None,
) -> None:
    """
    Apply structural-level multipliers to A and M_l.

    Each edge may contain:
        "structural_level": int in [1..5]

    weight *= structural_multipliers[level]

    If no structural_level is given, multiplier = 1.0.

    structural_multipliers : optional dict overriding default multipliers.
    """

    if structural_multipliers is None:
        structural_multipliers = DEFAULT_STRUCT_MULT

    for e in edges:
        i = e["from_index"]
        j = e["to_index"]
        lag = int(e["lag"])

        level = int(e.get("structural_level", 1))
        mult = float(structural_multipliers.get(level, 1.0))

        if lag == 0:
            A[j, i] *= mult
        else:
            if lag not in M_l:
                raise ValueError(f"lag {lag} missing in M_l")
            M_l[lag][j, i] *= mult
