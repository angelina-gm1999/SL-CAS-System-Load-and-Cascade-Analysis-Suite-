from __future__ import annotations

import numpy as np
from typing import List, Tuple


def build_cascade_edges(
    W: np.ndarray,
    activation_times: np.ndarray,
) -> List[Tuple[int, int]]:
    """
    Build directed cascade edges from adjacency + activation times.

    We keep edges i -> j such that:
        - W[i,j] != 0 (structural link)
        - activation_times[i] < activation_times[j]
        - both activation_times are finite

    This approximates "i contributed to j's failure" for a single episode.
    """

    W = np.asarray(W, dtype=float)
    t = np.asarray(activation_times, dtype=float)

    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError("W must be a square matrix.")
    if t.ndim != 1 or t.shape[0] != W.shape[0]:
        raise ValueError("activation_times must be 1D, length n.")

    n = W.shape[0]
    edges: List[Tuple[int, int]] = []

    for i in range(n):
        if not np.isfinite(t[i]):
            continue
        for j in range(n):
            if W[i, j] == 0:
                continue
            if not np.isfinite(t[j]):
                continue
            if t[i] < t[j]:
                edges.append((i, j))

    return edges


def extract_cascade_chains(
    W: np.ndarray,
    activation_times: np.ndarray,
    max_depth: int = 10,
) -> List[List[int]]:
    """
    Extract cascade chains as paths in the "causal" DAG built
    from adjacency matrix + activation order.

    Returns
    -------
    chains : list of paths
        Each path is a list of node indices [i0, i1, ..., ik].
    """
    edges = build_cascade_edges(W, activation_times)

    if not edges:
        return []

    n = W.shape[0]
    children = [[] for _ in range(n)]
    parents = [[] for _ in range(n)]

    for i, j in edges:
        children[i].append(j)
        parents[j].append(i)

    # Sources: nodes with outgoing edges but no incoming
    sources = [i for i in range(n) if children[i] and not parents[i]]

    chains: List[List[int]] = []

    def dfs(current: int, path: List[int]):
        if len(path) > max_depth:
            return

        # if leaf in cascade DAG → record chain
        if not children[current]:
            chains.append(path.copy())
            return

        for nxt in children[current]:
            if nxt in path:
                # guard against any weird cycles
                continue
            path.append(nxt)
            dfs(nxt, path)
            path.pop()

    for s in sources:
        dfs(s, [s])

    # If no sources found but edges exist (weird dense case), fall back:
    if not chains and edges:
        # brute-force start from all nodes that have children
        for i in range(n):
            if children[i]:
                dfs(i, [i])

    return chains
