from __future__ import annotations

import numpy as np


def node_pressure(
    x: float,
    lower: float,
    upper: float,
    *,
    soft_margin: float = 0.1,
) -> float:
    """
    Simple node pressure metric.

    0       → safe
    1       → at threshold
    >1      → past threshold
    """
    if lower >= upper:
        raise ValueError("lower must be < upper")

    center = 0.5 * (lower + upper)
    half_range = 0.5 * (upper - lower)

    d = abs(x - center) / half_range  # normalized distance from center

    # soft safe region
    if d < soft_margin:
        return 0.0

    # linear ramp to threshold
    score = (d - soft_margin) / (1.0 - soft_margin)
    return float(max(0.0, score))


def network_pressure(
    x: np.ndarray,
    thresholds: np.ndarray,
    adjacency: np.ndarray,
    soft_margin: float = 0.1,
    load_weight: float = 0.5,
) -> np.ndarray:
    """
    Node pressure + neighbor load contribution.

    Parameters
    ----------
    x : (n,) array
        Node state values (raw or KPI).
    thresholds : (n, 2) array
        Per-node [lower, upper] thresholds.
    adjacency : (n, n) array
        Node adjacency (influence weights).
    """

    x = np.asarray(x, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)
    adjacency = np.asarray(adjacency, dtype=float)

    n = x.shape[0]

    pres = np.zeros(n, dtype=float)

    # Direct pressure
    for i in range(n):
        lo, hi = thresholds[i]
        pres[i] = node_pressure(x[i], lo, hi, soft_margin=soft_margin)

    # Neighbor load
    neighbor_load = adjacency @ pres

    # Normalize neighbor load to [0,1]
    if neighbor_load.max() > 0:
        neighbor_load_norm = neighbor_load / neighbor_load.max()
    else:
        neighbor_load_norm = neighbor_load

    # Final pressure
    final = pres + load_weight * neighbor_load_norm
    return final
