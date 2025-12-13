from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any

import yaml

from .models import NodeSpec, EdgeSpec, MetricSpec, KpiSpec, OntologyBundle


def load_ontology_yaml(path: str | Path) -> Dict[str, Any]:
    """
    Load a YAML ontology file and return its raw dictionary content.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Ontology file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if raw is None:
        # Empty file or just comments
        return {}

    if not isinstance(raw, dict):
        raise TypeError(f"Expected mapping at top level of ontology YAML, got {type(raw)}")

    return raw


def load_ontology_bundle(path: str | Path) -> OntologyBundle:
    """
    Load an OntologyBundle from a YAML file.
    """
    raw = load_ontology_yaml(path)

    node_specs: Dict[str, NodeSpec] = {}
    for node_data in raw.get("nodes", []):
        node = NodeSpec(**node_data)
        node_specs[node.id] = node

    edge_specs: List[EdgeSpec] = []
    for edge_data in raw.get("edges", []):
        edge = EdgeSpec(**edge_data)
        edge_specs.append(edge)

    metric_specs: Dict[str, MetricSpec] = {}
    for metric_data in raw.get("metrics", []):
        metric = MetricSpec(**metric_data)
        metric_specs[metric.id] = metric

    kpi_specs: Dict[str, KpiSpec] = {}
    for kpi_data in raw.get("kpis", []):
        kpi = KpiSpec(**kpi_data)
        kpi_specs[kpi.id] = kpi

    return OntologyBundle(
        nodes=node_specs,
        edges=edge_specs,
        metrics=metric_specs,
        kpis=kpi_specs,
    )
