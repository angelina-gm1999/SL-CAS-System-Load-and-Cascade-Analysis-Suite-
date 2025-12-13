from __future__ import annotations

import numpy as np
from typing import List, Tuple


def find_cycles(adj: np.ndarray, max_cycle_len: int = 6) -> List[List[int]]:
    """
    Find simple directed cycles in adjacency matrix adj (n x n).

    Depth-first, no repeated nodes in a cycle.
    max_cycle_len prevents runaway detection.

    Returns list of cycles as lists of node indices.
    """

    n = adj.shape[0]
    cycles = []

    def dfs(start, current_path, visited):
        last = current_path[-1]

        # limit cycle length
        if len(current_path) > max_cycle_len:
            return

        for nxt in range(n):
            if adj[last, nxt] == 0:
                continue

            # back-edge → found cycle
            if nxt == start and len(current_path) > 1:
                cycles.append(current_path.copy())
            # continue DFS if not visited
            elif nxt not in visited:
                visited.add(nxt)
                current_path.append(nxt)
                dfs(start, current_path, visited)
                current_path.pop()
                visited.remove(nxt)

    for i in range(n):
        dfs(i, [i], {i})

    # normalize cycle order (sort lexicographically)
    norm = []
    for cyc in cycles:
        # rotate so smallest index is first
        m = min(cyc)
        k = cyc.index(m)
        cyc_norm = cyc[k:] + cyc[:k]
        if cyc_norm not in norm:
            norm.append(cyc_norm)

    return norm


def compute_loop_gain(W: np.ndarray, cycle: List[int]) -> float:
    """
    Compute loop gain for cycle:
        gain = product of weights along the directed cycle.

    W[i,j] is weight from i → j.
    """
    gain = 1.0
    L = len(cycle)
    for k in range(L):
        i = cycle[k]
        j = cycle[(k + 1) % L]
        gain *= W[i, j]
    return float(gain)


def detect_feedback_loops(W: np.ndarray, max_cycle_len: int = 6):
    """
    Detect feedback loops and compute loop gain.

    Returns:
        list of dict:
            {
                "cycle": [i,j,k,...],
                "gain": float,
                "type": "amplifying" | "damping"
            }
    """

    adj = (np.abs(W) > 0).astype(int)
    cycles = find_cycles(adj, max_cycle_len=max_cycle_len)

    out = []
    for cyc in cycles:
        g = compute_loop_gain(W, cyc)
        typ = "amplifying" if abs(g) > 1.0 else "damping"
        out.append(
            {
                "cycle": cyc,
                "gain": g,
                "type": typ,
            }
        )

    return out
