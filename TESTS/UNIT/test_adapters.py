import numpy as np

from slcascore.interface.adapters import (
    prepare_heatmap,
    prepare_cascade_graph,
    prepare_kpi_timeseries,
    prepare_risk_summary,
)


def test_prepare_heatmap_basic():
    m = {"a": 0.5, "b": 0.2}
    h = prepare_heatmap(m)

    assert set(h["labels"]) == {"a", "b"}
    assert len(h["values"]) == 2


def test_prepare_cascade_graph_structure():
    r = {
        "edges": [("a", "b"), ("b", "c")],
        "activated_nodes": ["b"],
        "levels": {"a": 0, "b": 1, "c": 2},
    }

    g = prepare_cascade_graph(r)
    assert len(g["nodes"]) == 3
    assert len(g["edges"]) == 2
    for n in g["nodes"]:
        assert "id" in n
        assert "level" in n


def test_prepare_kpi_timeseries():
    data = {
        "x": [1, 2, 3],
        "y": [0.1, 0.2],
    }
    out = prepare_kpi_timeseries(data)

    assert "series" in out
    assert len(out["series"]) == 2


def test_prepare_risk_summary_sorted():
    r = {
        "a": {"score": 0.2, "level": "stable"},
        "b": {"score": 0.9, "level": "pressure"},
    }

    out = prepare_risk_summary(r)
    nodes = out["nodes"]

    assert nodes[0]["id"] == "b"  # highest first
    assert nodes[1]["id"] == "a"
