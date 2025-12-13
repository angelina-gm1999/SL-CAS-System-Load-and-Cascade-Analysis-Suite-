from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Any


# ----------------------------------------------------------------------
# KPI Specification
# ----------------------------------------------------------------------

@dataclass
class KPISpec:
    """
    Canonical descriptor for a KPI.

    Fields
    ------
    name : str
        Unique KPI name ('load', 'latency', 'variance', etc.)
    bucket : str
        Which layer this KPI belongs to:
            'base', 'derived', 'stress', 'latent'
    normalizer : Callable[[float, Optional[dict]], float]
        Function that converts raw value → normalized [0,1].
    transform : Optional[Callable[[float], float]]
        Pre-normalization transform (e.g., log, zscore, ratio).
    derived_fn : Optional[Callable[..., float]]
        Function to compute derived KPI from base/history.
    stress_fn : Optional[Callable[..., float]]
        Function to compute stress indicators from history.
    invertible : bool
        Whether transform is invertible (important for filtering Jacobians).
    observable : bool
        Whether sensors provide direct measurements for this KPI.
    meta : dict
        Extra metadata (node-class applicability, units, etc.)
    """

    name: str
    bucket: str
    normalizer: Callable[[float, Optional[dict]], float]
    transform: Optional[Callable[[float], float]] = None
    derived_fn: Optional[Callable[..., float]] = None
    stress_fn: Optional[Callable[..., float]] = None
    invertible: bool = True
    observable: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------

class KPIRegistry:
    """
    Global registry of all KPIs used across SL-CAS.

    Allows:
      - dynamic registration
      - lookup by KPI name
      - bucket-wise queries
      - filtering for observables / derived / stress KPIs
    """

    def __init__(self):
        self._registry: Dict[str, KPISpec] = {}

    # ----------------------------------------------
    # Registration
    # ----------------------------------------------
    def register(self, spec: KPISpec):
        name = spec.name.lower()
        if name in self._registry:
            raise KeyError(f"KPI '{name}' already registered.")
        self._registry[name] = spec

    # ----------------------------------------------
    # Lookup
    # ----------------------------------------------
    def get(self, name: str) -> KPISpec:
        key = name.lower()
        if key not in self._registry:
            raise KeyError(f"KPI '{name}' not registered.")
        return self._registry[key]

    def exists(self, name: str) -> bool:
        return name.lower() in self._registry

    # ----------------------------------------------
    # Queries
    # ----------------------------------------------
    def by_bucket(self, bucket: str) -> Dict[str, KPISpec]:
        bucket = bucket.lower()
        return {k: v for k, v in self._registry.items() if v.bucket == bucket}

    def observables(self) -> Dict[str, KPISpec]:
        return {k: v for k, v in self._registry.items() if v.observable}

    def derived(self) -> Dict[str, KPISpec]:
        return {k: v for k, v in self._registry.items() if v.derived_fn is not None}

    def stress(self) -> Dict[str, KPISpec]:
        return {k: v for k, v in self._registry.items() if v.stress_fn is not None}

    # ----------------------------------------------
    # Debug helper
    # ----------------------------------------------
    def summary(self) -> Dict[str, Any]:
        out = {}
        for name, spec in self._registry.items():
            out[name] = {
                "bucket": spec.bucket,
                "observable": spec.observable,
                "invertible": spec.invertible,
                "derived": spec.derived_fn is not None,
                "stress": spec.stress_fn is not None,
            }
        return out


# ----------------------------------------------------------------------
# GLOBAL INSTANCE
# ----------------------------------------------------------------------

KPI_REGISTRY = KPIRegistry()


# ----------------------------------------------------------------------
# Convenience registration API
# ----------------------------------------------------------------------

def register_kpi(
    name: str,
    bucket: str,
    normalizer: Callable[[float, Optional[dict]], float],
    transform: Optional[Callable[[float], float]] = None,
    derived_fn: Optional[Callable[..., float]] = None,
    stress_fn: Optional[Callable[..., float]] = None,
    invertible: bool = True,
    observable: bool = False,
    meta: Optional[Dict[str, Any]] = None,
):
    spec = KPISpec(
        name=name,
        bucket=bucket,
        normalizer=normalizer,
        transform=transform,
        derived_fn=derived_fn,
        stress_fn=stress_fn,
        invertible=invertible,
        observable=observable,
        meta=meta or {},
    )
    KPI_REGISTRY.register(spec)


# ----------------------------------------------------------------------
# DEFAULT KPI REGISTRATION
# (can be expanded with more indicators)
# ----------------------------------------------------------------------

from slcascore.kpi.normalization import (
    normalize_load,
    normalize_latency,
    normalize_variance,
    normalize_rate,
    normalize_resilience_deficit,
    normalize_reliability_deficit,
    normalize_external_shock,
)


# Base KPIs
register_kpi("load", "base", normalize_load, observable=True)
register_kpi("latency", "base", normalize_latency, observable=True)
register_kpi("variance", "base", normalize_variance, observable=True)

# Reliability / resilience KPIs
register_kpi("reliability_deficit", "base", normalize_reliability_deficit)
register_kpi("resilience_deficit", "base", normalize_resilience_deficit)

# Rates
register_kpi("failure_rate", "base", normalize_rate)
register_kpi("error_rate", "base", normalize_rate)

# External shocks
register_kpi("external_shock", "base", normalize_external_shock)
