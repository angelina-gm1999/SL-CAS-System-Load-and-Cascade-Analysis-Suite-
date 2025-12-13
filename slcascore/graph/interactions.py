from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple, Mapping


# ============================================================
# Weight classes W1–W4
# ============================================================

DEFAULT_WEIGHT_CLASS_VALUES: Dict[str, float] = {
    "W1": 0.10,  # micro influence
    "W2": 0.30,  # meso influence
    "W3": 0.60,  # macro influence
    "W4": 1.00,  # critical influence
}


def resolve_weight_value(
    edge: Mapping[str, Any],
    weight_table: Optional[Dict[str, float]] = None,
    default_class: str = "W2",
) -> float:
    """
    Resolve numeric weight for an edge.

    Priority:
    1) explicit 'weight' (float)
    2) 'weight_class' (e.g. 'W3') via weight_table
    3) fallback to default_class via weight_table
    """
    if "weight" in edge and edge["weight"] is not None:
        return float(edge["weight"])

    table = weight_table or DEFAULT_WEIGHT_CLASS_VALUES
    wc = str(edge.get("weight_class", default_class))

    if wc not in table:
        raise KeyError(f"Unknown weight class '{wc}'")

    return float(table[wc])


# ============================================================
# Propagation modes PM1–PM6
# ============================================================

# Canonical KPI buckets used in routing.
VALID_BUCKETS = {
    "load",
    "latency",
    "variance",
    "reliability_deficit",
    "resilience_deficit",
    "stress",
    "acceleration",
}


def _canonical_route_for_mode(mode: str) -> Tuple[str, str]:
    """
    Default routing per propagation mode.

    PM1: load → latency
    PM2: latency → variance
    PM3: variance → acceleration (stress channel)
    PM4: collapse / failure → stress (handled specially)
    PM5: signal propagation → stress
    PM6: external shock → load
    """
    m = mode.upper()
    if m == "PM1":
        return "load", "latency"
    if m == "PM2":
        return "latency", "variance"
    if m == "PM3":
        return "variance", "acceleration"
    if m == "PM4":
        # collapse mode – routing handled separately but we give a default
        return "stress", "stress"
    if m == "PM5":
        return "stress", "stress"
    if m == "PM6":
        return "load", "load"

    raise ValueError(f"Unknown propagation mode '{mode}'")


def _parse_route_string(route: str) -> Tuple[str, str]:
    """
    Parse custom propagation_route strings of the form:

        'load_to_stress'
        'variance_to_resilience_deficit'
        'latency_to_variance'

    Returns (source_bucket, target_bucket).
    """
    token = route.strip().lower()
    if "_to_" not in token:
        raise ValueError(
            f"Invalid propagation_route '{route}'. "
            "Expected pattern like 'load_to_stress'."
        )

    src, tgt = token.split("_to_", 1)

    if src not in VALID_BUCKETS:
        raise ValueError(f"Unknown source bucket '{src}' in route '{route}'")
    if tgt not in VALID_BUCKETS:
        raise ValueError(f"Unknown target bucket '{tgt}' in route '{route}'")

    return src, tgt


def resolve_route(
    edge: Mapping[str, Any],
) -> Tuple[str, str]:
    """
    Resolve (source_bucket, target_bucket) for an edge.

    Priority:
    1) explicit 'propagation_route' like 'load_to_stress'
    2) canonical route implied by 'propagation_mode' or 'mode'
    """
    # 1) explicit custom route
    route = edge.get("propagation_route")
    if route:
        return _parse_route_string(str(route))

    # 2) propagation mode
    mode = edge.get("propagation_mode") or edge.get("mode") or "PM1"
    return _canonical_route_for_mode(str(mode))


# ============================================================
# InteractionSpec dataclass (optional helper)
# ============================================================

@dataclass
class InteractionSpec:
    """
    Canonical representation of an interaction edge.

    This is a convenience wrapper. Runtime engines can still
    operate on plain dict edges if they want.
    """
    from_node: str
    to_node: str

    # Either explicit numeric weight or a semantic weight class.
    weight: Optional[float] = None
    weight_class: Optional[str] = None

    # Propagation mode (PM1..PM6)
    mode: str = "PM1"

    # Optional string like 'load_to_stress'
    propagation_route: Optional[str] = None

    # Arbitrary extra parameters (nonlinearity, thresholds, etc.)
    params: Optional[Dict[str, Any]] = None

    def resolve_weight(
        self,
        weight_table: Optional[Dict[str, float]] = None,
        default_class: str = "W2",
    ) -> float:
        edge_view = {
            "weight": self.weight,
            "weight_class": self.weight_class,
        }
        return resolve_weight_value(edge_view, weight_table, default_class)

    def resolve_route(self) -> Tuple[str, str]:
        edge_view = {
            "propagation_route": self.propagation_route,
            "propagation_mode": self.mode,
        }
        return resolve_route(edge_view)
