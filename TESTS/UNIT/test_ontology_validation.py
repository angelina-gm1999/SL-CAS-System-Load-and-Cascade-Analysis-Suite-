from slcascore.ontology.validation import (
    validate_node_references,
    validate_edge_parameters,
    validate_kpi_transform_compatibility,
    validate_resilience_thresholds,
    detect_illegal_cycles,
    validate_ontology,
)

from slcascore.ontology.models import (
    NodeSpec,
    EdgeSpec,
    KpiSpec,
    OntologyBundle,
)


def make_bundle(nodes, edges, kpis):
    return OntologyBundle(
        nodes={n.id: n for n in nodes},
        edges=list(edges),
        metrics={},
        kpis={k.id: k for k in kpis},
    )


def test_validate_node_references_missing_target():
    nodes = [NodeSpec(id="A", name="A")]
    edges = [
        EdgeSpec(
            from_id="A",
            to_id="Z",       # Z does not exist
            weight=0.5,
            lag_steps=0,
        )
    ]

    bundle = make_bundle(nodes, edges, [])
    errs = validate_node_references(bundle)

    assert any("Z" in e for e in errs)


def test_validate_edge_parameters_flags_bad_values():
    nodes = [
        NodeSpec(id="A", name="A"),
        NodeSpec(id="B", name="B"),
    ]
    edges = [
        EdgeSpec(
            from_id="A",
            to_id="B",
            weight=-0.1,    # invalid
            lag_steps=-1,   # invalid
        )
    ]

    bundle = make_bundle(nodes, edges, [])
    errs = validate_edge_parameters(bundle)

    assert any("lag_steps" in e for e in errs)
    assert any("weight" in e for e in errs)


def test_validate_kpi_transform_requires_nonempty_formula():
    nodes = []
    edges = []

    kpi_bad = KpiSpec(
        id="k1",
        name="Bad KPI",
        formula="   ",          # blank on purpose
        description=None,
    )

    bundle = make_bundle(nodes, edges, [kpi_bad])
    errs = validate_kpi_transform_compatibility(bundle)

    assert any("non-empty formula" in e for e in errs)


def test_resilience_thresholds_no_errors_for_minimal_model():
    # Our current NodeSpec has no explicit thresholds,
    # so this should always return [] for now.
    nodes = [NodeSpec(id="A", name="A")]
    bundle = make_bundle(nodes, [], [])

    errs = validate_resilience_thresholds(bundle)
    assert errs == []


def test_detect_illegal_cycles_two_node_cycle():
    nodes = [
        NodeSpec(id="A", name="A"),
        NodeSpec(id="B", name="B"),
    ]
    edges = [
        EdgeSpec(from_id="A", to_id="B", weight=0.5, lag_steps=0),
        EdgeSpec(from_id="B", to_id="A", weight=0.5, lag_steps=0),
    ]

    bundle = make_bundle(nodes, edges, [])
    errs = detect_illegal_cycles(bundle)

    assert len(errs) >= 1
    assert "Cycle detected" in errs[0]


def test_master_validator_combines_errors():
    nodes = [NodeSpec(id="A", name="A")]
    edges = [
        EdgeSpec(from_id="A", to_id="Z", weight=2.0, lag_steps=-1),
    ]
    kpis = [
        KpiSpec(id="k1", name="Bad KPI", formula="  ", description=None),
    ]

    bundle = make_bundle(nodes, edges, kpis)
    errs = validate_ontology(bundle)

    # Should catch node ref, edge params, and KPI issues
    assert len(errs) >= 3
