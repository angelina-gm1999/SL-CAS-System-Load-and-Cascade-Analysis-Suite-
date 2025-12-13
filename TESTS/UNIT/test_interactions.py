from slcascore.graph.interactions import (
    DEFAULT_WEIGHT_CLASS_VALUES,
    resolve_weight_value,
    resolve_route,
    InteractionSpec,
)


def test_resolve_weight_prefers_explicit_weight():
    edge = {
        "weight": 0.9,
        "weight_class": "W1",
    }
    w = resolve_weight_value(edge)
    assert abs(w - 0.9) < 1e-9  # explicit weight wins


def test_resolve_weight_uses_class_when_no_explicit_weight():
    edge = {
        "weight_class": "W3",
    }
    w = resolve_weight_value(edge)
    assert abs(w - DEFAULT_WEIGHT_CLASS_VALUES["W3"]) < 1e-9


def test_resolve_route_canonical_mode_pm1():
    edge = {
        "propagation_mode": "PM1",
    }
    src, tgt = resolve_route(edge)
    assert src == "load"
    assert tgt == "latency"


def test_resolve_route_custom_route():
    edge = {
        "propagation_route": "variance_to_resilience_deficit",
        "propagation_mode": "PM1",  # should be ignored if route is present
    }
    src, tgt = resolve_route(edge)
    assert src == "variance"
    assert tgt == "resilience_deficit"


def test_interaction_spec_helpers():
    spec = InteractionSpec(
        from_node="A",
        to_node="B",
        weight_class="W4",
        mode="PM2",
        propagation_route="latency_to_variance",
    )

    w = spec.resolve_weight()
    src, tgt = spec.resolve_route()

    assert w == DEFAULT_WEIGHT_CLASS_VALUES["W4"]
    assert src == "latency"
    assert tgt == "variance"
