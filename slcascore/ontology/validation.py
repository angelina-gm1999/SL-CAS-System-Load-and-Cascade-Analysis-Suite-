from __future__ import annotations

from typing import List
import networkx as nx

from .models import OntologyBundle


# ---------------------------
# Core Validation Functions
# ---------------------------


def validate_node_references(bundle: OntologyBundle) -> List[str]:
    """
    Ensure every edge.from_id and edge.to_id exist in bundle.nodes.
    Return a list of error strings (empty if valid).
    """
    errors: List[str] = []
    node_ids = set(bundle.nodes.keys())

    for edge in bundle.edges:
        if edge.from_id not in node_ids:
            errors.append(
                f"Edge {edge.from_id}->{edge.to_id}: from_id '{edge.from_id}' not found."
            )
        if edge.to_id not in node_ids:
            errors.append(
                f"Edge {edge.from_id}->{edge.to_id}: to_id '{edge.to_id}' not found."
            )

    return errors


def validate_edge_parameters(bundle: OntologyBundle) -> List[str]:
    """
    Validate basic edge parameters: lag_steps and weight range.
    """
    errors: List[str] = []

    for edge in bundle.edges:
        if edge.lag_steps < 0:
            errors.append(
                f"Edge {edge.from_id}->{edge.to_id}: lag_steps must be >= 0."
            )

        # You can tune this later; for now, keep weights in [0, 1]
        if not (0.0 <= edge.weight <= 1.0):
            errors.append(
                f"Edge {edge.from_id}->{edge.to_id}: weight must be in [0, 1]."
            )

    return errors


def validate_kpi_transform_compatibility(bundle: OntologyBundle) -> List[str]:
    """
    In this minimal ontology, KPI only has a formula and name.
    We at least enforce that the formula is non-empty.
    """
    errors: List[str] = []

    for kpi in bundle.kpis.values():
        formula = (kpi.formula or "").strip()
        if not formula:
            errors.append(f"KPI '{kpi.id}' must have a non-empty formula.")

    return errors


def validate_resilience_thresholds(bundle: OntologyBundle) -> List[str]:
    """
    Placeholder in this minimal ontology: NodeSpec does not yet
    carry explicit resilience thresholds, so we return no errors.
    Kept only so existing imports don't break.
    """
    return []


def detect_illegal_cycles(bundle: OntologyBundle) -> List[str]:
    """
    Use networkx to detect directed cycles.

    Cycles are allowed in the model, but we flag them so the
    engine / user can treat them as potentially risky.
    """
    errors: List[str] = []

    G = nx.DiGraph()
    for edge in bundle.edges:
        G.add_edge(edge.from_id, edge.to_id)

    cycles = list(nx.simple_cycles(G))
    for c in cycles:
        cycle_str = " -> ".join(c)
        errors.append(f"Cycle detected: {cycle_str}")

    return errors


# ---------------------------
# Master Validator
# ---------------------------


def validate_ontology(bundle: OntologyBundle) -> List[str]:
    """
    Run all validation checks and return the combined list of errors.
    """
    errors: List[str] = []
    errors.extend(validate_node_references(bundle))
    errors.extend(validate_edge_parameters(bundle))
    errors.extend(validate_kpi_transform_compatibility(bundle))
    errors.extend(validate_resilience_thresholds(bundle))
    errors.extend(detect_illegal_cycles(bundle))
    return errors
