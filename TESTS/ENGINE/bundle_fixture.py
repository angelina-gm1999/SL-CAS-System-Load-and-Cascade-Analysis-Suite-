from __future__ import annotations

from types import SimpleNamespace


def make_minimal_bundle():
    """
    Minimal ontology bundle for system tests.
    Only includes attributes actually used by build_engine.
    """

    return SimpleNamespace(
        # Backbone needs these
        index_map={},          # or a tiny fake map if required
        transforms={},
        edges=[],

        # Observation model needs these
        kpi_specs={},
        noise_rules={},
        sensor_config={},
    )
