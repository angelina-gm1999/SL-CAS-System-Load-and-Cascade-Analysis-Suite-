from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest

from slcascore.config.schemas import RunConfig


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(123)


@pytest.fixture(scope="session")
def run_config():
    # Must satisfy your RunConfig schema (name is required).
    return RunConfig(
        name="system-test",
        description="System-level tests aligned with v2 SimulationEngine/Backbone",
        data_sources=[],
        dt=1.0,
        horizon_steps=10,
        random_seed=123,
    )


@pytest.fixture(scope="session")
def ontology_bundle():
    """
    Minimal bundle shaped like your project expects:
      - nodes: dict of node_id -> spec placeholder (can be dict)
      - edges: list of raw edge dicts with from/to/weight/mode
    """
    nodes = {
        "A": {"node_class": "supply"},
        "B": {"node_class": "supply"},
    }

    edges = [
        {
            "from": "A",
            "to": "B",
            "weight": 0.5,
            "propagation_mode": "PM1",
            "params": {},
        }
    ]

    # Optional orders/windows (safe defaults are fine too)
    derived_order = {"A": {}, "B": {}}
    stress_order = {"A": {}, "B": {}}
    history_windows = {"A": 5, "B": 5}

    return SimpleNamespace(
        nodes=nodes,
        edges=edges,
        derived_order=derived_order,
        stress_order=stress_order,
        history_windows=history_windows,
    )
