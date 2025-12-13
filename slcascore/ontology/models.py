from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------
# NODE SPEC
# ---------------------------------------------------------------------

class NodeSpec(BaseModel):
    """
    One node in the system graph (e.g., domain, submodule, component).
    """
    id: str = Field(..., description="Unique node identifier")
    name: str = Field(..., description="Human-readable name")
    domain: Optional[str] = Field(
        None,
        description="Domain or category this node belongs to"
    )
    critical: bool = Field(
        False,
        description="Whether this node is considered critical"
    )


# ---------------------------------------------------------------------
# EDGE SPEC
# ---------------------------------------------------------------------

class EdgeSpec(BaseModel):
    """
    Directed edge between nodes in the system graph.
    """
    from_id: str = Field(..., description="Source node id")
    to_id: str = Field(..., description="Target node id")
    weight: float = Field(
        1.0,
        description="Influence weight from source to target"
    )
    lag_steps: int = Field(
        0,
        description="Discrete time lag (in steps) for propagation"
    )
    # optional nonlinear parameters (added during preset work)
    type: Optional[str] = Field("linear", description="Relationship type")
    params: Optional[dict] = Field(default_factory=dict)


# ---------------------------------------------------------------------
# METRIC SPEC
# ---------------------------------------------------------------------

class MetricSpec(BaseModel):
    """
    Raw or transformed metric attached to a node.
    """
    id: str = Field(..., description="Metric id")
    name: str = Field(..., description="Metric name")
    unit: Optional[str] = Field(None, description="Measurement unit")
    node_id: Optional[str] = Field(
        None,
        description="Node this metric is tied to"
    )

    # transform to apply in model space
    transform: Optional[str] = Field(
        None,
        description="Transform name ('log', 'logit', etc.)"
    )

    # NEW — required for ingest
    source_column: Optional[str] = Field(
        None,
        description="Column in raw data used for ingest"
    )

    # NEW — domain support
    support: Optional[str] = Field(
        None,
        description="Domain: positive, unit_interval, bounded_count"
    )

    # NEW — metric-level bounds
    min_value: Optional[float] = Field(None, description="Lower bound")
    max_value: Optional[float] = Field(None, description="Upper bound")


# ---------------------------------------------------------------------
# KPI SPEC
# ---------------------------------------------------------------------

class KpiSpec(BaseModel):
    """
    A derived KPI, expressed as a formula over metrics.
    """
    id: str = Field(..., description="KPI id")
    name: str = Field(..., description="Human-readable name")
    formula: str = Field(..., description="Expression over metrics")
    description: Optional[str] = Field(
        None,
        description="Meaning / purpose of this KPI"
    )


# ---------------------------------------------------------------------
# BUNDLE
# ---------------------------------------------------------------------

class OntologyBundle(BaseModel):
    """
    A full ontology bundle after merging:
        - nodes
        - edges
        - metrics
        - KPIs
        - version metadata (skeleton / preset / override)
    """
    nodes: Dict[str, NodeSpec]
    edges: List[EdgeSpec]
    metrics: Dict[str, MetricSpec]
    kpis: Dict[str, KpiSpec]

    # NEW — version metadata
    ontology_version: Optional[str] = None
    skeleton_version: Optional[str] = None
    preset_version: Optional[str] = None
    override_version: Optional[str] = None
