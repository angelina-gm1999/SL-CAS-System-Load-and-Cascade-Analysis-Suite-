from __future__ import annotations
import numpy as np
from typing import Dict, List, Tuple

# -------------------------------------------------------------------
# Unified Node Risk Scoring
# -------------------------------------------------------------------

def aggregate_detectors(
    pressure: Dict[str, float],
    acceleration: Dict[str, float],
    volatility: Dict[str, float],
    cascade_prob: Dict[str, float],
    weights: Dict[str, float] | None = None,
) -> Dict[str, float]:
    """
    Combine detection outputs into a single risk score R_i for each node.
    
    Inputs:
        pressure[node]       ∈ [0, ∞)
        acceleration[node]   ∈ ℝ
        volatility[node]     ∈ [0, ∞)
        cascade_prob[node]   ∈ [0, 1]
    
    weights:
        { 'pressure', 'acceleration', 'volatility', 'cascade' }
        Default: pressure dominates.

    Returns:
        unified[node] ∈ [0, 1]  normalized
    """

    if weights is None:
        weights = {
            "pressure": 0.45,
            "acceleration": 0.25,
            "volatility": 0.15,
            "cascade": 0.15,
        }

    # Normalize each metric to [0,1] per vector
    def normalize(vec: Dict[str, float]) -> Dict[str, float]:
        vals = np.array(list(vec.values()), dtype=float)
        lo, hi = float(np.min(vals)), float(np.max(vals))
        if hi - lo < 1e-12:
            return {k: 0.0 for k in vec}
        return {k: float((v - lo) / (hi - lo)) for k, v in vec.items()}

    p = normalize(pressure)
    a = normalize(acceleration)
    v = normalize(volatility)
    c = cascade_prob  # already ∈ [0,1]

    unified = {}
    for node in pressure:
        unified[node] = (
            weights["pressure"] * p[node]
            + weights["acceleration"] * a[node]
            + weights["volatility"] * v[node]
            + weights["cascade"] * c[node]
        )

    return unified


# -------------------------------------------------------------------
# Node Classification
# -------------------------------------------------------------------

def classify_nodes(unified: Dict[str, float]) -> Dict[str, str]:
    """
    Classify nodes into:
    stable (0–0.5)
    watch (0.5–0.8)
    pressure (0.8–1.0)
    active (>1.0, but unified is normalized so this shouldn't happen)
    """
    labels = {}
    for node, r in unified.items():
        if r < 0.5:
            labels[node] = "stable"
        elif r < 0.8:
            labels[node] = "watch"
        elif r <= 1.0:
            labels[node] = "pressure"
        else:
            labels[node] = "active"
    return labels


# -------------------------------------------------------------------
# Domain-Level Summaries
# -------------------------------------------------------------------

def summarize_by_domain(
    node_labels: Dict[str, str],
    node_to_domain: Dict[str, str],
) -> Dict[str, Dict[str, int]]:
    """
    Count node states per domain.

    Output:
        domain → { stable: x, watch: y, pressure: z, active: w }
    """
    summary = {}
    for node, label in node_labels.items():
        domain = node_to_domain[node]
        if domain not in summary:
            summary[domain] = {"stable": 0, "watch": 0, "pressure": 0, "active": 0}
        summary[domain][label] += 1
    return summary


# -------------------------------------------------------------------
# Multi-domain Risk Clusters
# -------------------------------------------------------------------

def detect_multi_domain_clusters(
    unified: Dict[str, float],
    node_to_domain: Dict[str, str],
    threshold: float = 0.75,
    min_size: int = 2,
) -> List[List[str]]:
    """
    Group nodes into clusters of cross-domain risk.
    Simplest heuristic: any group of nodes with risk ≥ threshold
    sorted by domain.

    Returns:
        list of clusters; each cluster is a list of node IDs.
    """
    high_nodes = [n for n, r in unified.items() if r >= threshold]

    if not high_nodes:
        return []

    # group by domain
    domain_groups = {}
    for n in high_nodes:
        d = node_to_domain[n]
        domain_groups.setdefault(d, []).append(n)

    # only keep domains with enough nodes
    clusters = []
    for dom, nodes in domain_groups.items():
        if len(nodes) >= min_size:
            clusters.append(nodes)

    return clusters


# -------------------------------------------------------------------
# Narrative Risk Model
# -------------------------------------------------------------------

def build_narrative(
    node_labels: Dict[str, str],
    domain_summary: Dict[str, Dict[str, int]],
    clusters: List[List[str]],
) -> str:
    """
    Generate a short narrative summary.
    This is intentionally simple and will be used by the reporting/UI layer.
    """
    lines = []

    # Domain overview
    for domain, counts in domain_summary.items():
        lines.append(
            f"Domain '{domain}': {counts['pressure']} pressure nodes, "
            f"{counts['watch']} watch, {counts['stable']} stable."
        )

    # Cluster summary
    if clusters:
        lines.append("High-risk cross-domain clusters detected:")
        for cluster in clusters:
            ls = ", ".join(cluster)
            lines.append(f"  • {ls}")
    else:
        lines.append("No cross-domain clusters detected.")

    return "\n".join(lines)
