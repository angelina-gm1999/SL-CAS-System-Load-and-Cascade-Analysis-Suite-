from __future__ import annotations
import yaml
from pathlib import Path
from typing import Dict, Any

from slcascore.ontology.models import (
    NodeSpec,
    EdgeSpec,
    MetricSpec,
    KpiSpec,
    OntologyBundle
)

# ------------------------------------------------------------
# YAML LOADER
# ------------------------------------------------------------
def load_yaml(path: str | Path) -> dict:
    """Simple wrapper around yaml.safe_load."""
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


# ------------------------------------------------------------
# GENERIC BUNDLE LOADER (base / preset / override)
# ------------------------------------------------------------
def load_bundle(path: str | Path,
                skeleton_version: str | None = None,
                preset_version: str | None = None,
                override_version: str | None = None) -> OntologyBundle:

    raw = load_yaml(path)

    # Nodes
    nodes = {n["id"]: NodeSpec(**n) for n in raw.get("nodes", [])}

    # Edges
    edges = [
        EdgeSpec(
            from_id=e["from"],
            to_id=e["to"],
            weight=e.get("weight", 1.0),
            lag_steps=e.get("lag", 0),
            type=e.get("type", "linear"),
            params=e.get("params", {}),
        )
        for e in raw.get("edges", [])
    ]

    # Metrics
    metrics = {m["id"]: MetricSpec(**m) for m in raw.get("metrics", [])}

    # KPIs
    kpis = {k["id"]: KpiSpec(**k) for k in raw.get("kpis", [])}

    return OntologyBundle(
        nodes=nodes,
        edges=edges,
        metrics=metrics,
        kpis=kpis,
        skeleton_version=skeleton_version,
        preset_version=preset_version,
        override_version=override_version,
    )


# ------------------------------------------------------------
# MERGE OPERATION: overlay wins on conflicts
# ------------------------------------------------------------
def merge_bundles(base: OntologyBundle,
                  overlay: OntologyBundle) -> OntologyBundle:

    merged = OntologyBundle(
        nodes={**base.nodes, **overlay.nodes},
        edges=base.edges + overlay.edges,
        metrics={**base.metrics, **overlay.metrics},
        kpis={**base.kpis, **overlay.kpis},
        skeleton_version=base.skeleton_version,
        preset_version=overlay.preset_version or base.preset_version,
        override_version=overlay.override_version or base.override_version,
    )

    return merged


# ------------------------------------------------------------
# FULL PRESET SYSTEM:
# base  <- preset  <- override
# ------------------------------------------------------------
def load_preset_system(
    base_path: str | Path,
    preset_path: str | Path | None = None,
    override_path: str | Path | None = None,
    skeleton_version: str = "1.0.0",
    preset_version: str | None = None,
    override_version: str | None = None,
) -> OntologyBundle:

    # Load base
    base = load_bundle(
        base_path,
        skeleton_version=skeleton_version
    )

    merged = base

    # Load preset (manufacturing, logistics, healthcare…)
    if preset_path is not None:
        preset = load_bundle(
            preset_path,
            preset_version=preset_version
        )
        merged = merge_bundles(merged, preset)

    # Load override (client-specific modifications)
    if override_path is not None:
        override = load_bundle(
            override_path,
            override_version=override_version
        )
        merged = merge_bundles(merged, override)

    return merged
