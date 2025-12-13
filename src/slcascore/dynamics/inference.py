from __future__ import annotations

import numpy as np
from typing import Dict, Any


def apply_inference(
    A: np.ndarray,
    M_l: Dict[int, np.ndarray],
    edges: list[Dict[str, Any]],
) -> None:
    """
    Apply inference vectors to A and M_l in-place.

    Each edge may contain:
      "inference": {
          "type": str,
          "multiplier": float
      }

    The multiplier is applied directly to the propagation weight.

    Parameters
    ----------
    A : np.ndarray
        Instantaneous operator (modified in place).

    M_l : dict[int -> np.ndarray]
        Lagged operators (modified in place).

    edges : list of dict
        Each dict must include:
           from_index, to_index, weight, lag
        Optional:
           inference: { "multiplier": number }
    """
    for e in edges:
        i = e["from_index"]
        j = e["to_index"]
        lag = int(e["lag"])

        # default multiplier = 1.0
        inf = e.get("inference", {})
        mult = float(inf.get("multiplier", 1.0))

        if lag == 0:
            A[j, i] *= mult
        else:
            if lag not in M_l:
                raise ValueError(f"lag {lag} not in existing M_l")
            M_l[lag][j, i] *= mult
