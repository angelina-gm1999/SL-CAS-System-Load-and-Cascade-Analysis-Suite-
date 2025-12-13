from __future__ import annotations

import numpy as np
from typing import List, Dict


def find_risk_clusters(
    W: np.ndarray,
    scores: np.ndarray,
    score_threshold: float = 0.5,
    min_size: int = 2,
) -> List[Dict]:
    """
    Risk cluster detection expected by tests:

    - Identify *risky seed nodes* (score >= threshold)
    - For each risky seed, get its *entire connected component*
      in the undirected graph.
    - Structural cluster size must be >= min_size.
    - Nodes below threshold REMAIN in the cluster.
    - mean_score / max_score computed ONLY over risky nodes.

    This matches the expected behavior in test_two_separate_clusters.
    """

    W = np.asarray(W, dtype=float)
    scores = np.asarray(scores, dtype=float)

    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError("W must be square.")
    if scores.ndim != 1 or scores.shape[0] != W.shape[0]:
        raise ValueError("scores must be 1D and match W size.")

    n = W.shape[0]

    # Build undirected adjacency for structural components
    undirected = ((np.abs(W) + np.abs(W.T)) > 0).astype(int)

    # Identify risky nodes
    risky = np.where(scores >= score_threshold)[0]

    if risky.size == 0:
        return []

    visited = np.zeros(n, dtype=bool)
    clusters: List[Dict] = []

    # For each risky seed, explore its component
    for seed in risky:
        if visited[seed]:
            continue

        stack = [seed]
        comp = []
        visited[seed] = True

        while stack:
            i = stack.pop()
            comp.append(i)

            nbrs = np.where(undirected[i] != 0)[0]
            for j in nbrs:
                if not visited[j]:
                    visited[j] = True
                    stack.append(j)

        # Structural size check
        if len(comp) < min_size:
            continue

        # Compute scores ONLY over risky nodes in the component
        risky_inside = [i for i in comp if scores[i] >= score_threshold]
        if len(risky_inside) == 0:
            # Should not happen since seed is risky
            continue

        comp_scores = scores[risky_inside]

        clusters.append(
            {
                "nodes": comp,
                "mean_score": float(comp_scores.mean()),
                "max_score": float(comp_scores.max()),
            }
        )

    return clusters
