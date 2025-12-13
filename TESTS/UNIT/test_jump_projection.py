import numpy as np

from slcascore.events.projection import (
    project_scalar_to_domain,
    apply_jump_projection,
)


def test_project_scalar_real():
    x = project_scalar_to_domain(5.0, {"support": "real"})
    assert x == 5.0


def test_project_scalar_positive():
    x1 = project_scalar_to_domain(-0.1, {"support": "positive", "epsilon": 1e-3})
    x2 = project_scalar_to_domain(2.0, {"support": "positive"})
    assert np.isclose(x1, 1e-3)
    assert np.isclose(x2, 2.0)


def test_project_scalar_unit_interval():
    x_low = project_scalar_to_domain(-1.0, {"support": "unit_interval"})
    x_mid = project_scalar_to_domain(0.4, {"support": "unit_interval"})
    x_high = project_scalar_to_domain(2.0, {"support": "unit_interval"})
    assert np.isclose(x_low, 0.0)
    assert np.isclose(x_mid, 0.4)
    assert np.isclose(x_high, 1.0)


def test_project_scalar_bounded():
    spec = {"support": "bounded", "min_value": -1.0, "max_value": 2.0}
    x1 = project_scalar_to_domain(-5.0, spec)
    x2 = project_scalar_to_domain(0.5, spec)
    x3 = project_scalar_to_domain(10.0, spec)

    assert np.isclose(x1, -1.0)
    assert np.isclose(x2, 0.5)
    assert np.isclose(x3, 2.0)


def test_apply_jump_projection_mixed_domains():
    state = np.array([0.5, -0.5, 0.9, 5.0])
    jumps = np.array([0.6, 0.1, 0.5, -10.0])

    domain_specs = [
        {"support": "unit_interval"},                # 0.5 + 0.6 -> 1.1 -> 1.0
        {"support": "positive", "epsilon": 1e-4},    # -0.5 + 0.1 -> -0.4 -> 1e-4
        {"support": "bounded", "min_value": 0.0, "max_value": 1.0},  # 0.9 + 0.5 -> 1.4 -> 1.0
        {"support": "real"},                         # 5.0 - 10.0 -> -5.0, allowed
    ]

    new_state = apply_jump_projection(state, jumps, domain_specs)

    assert np.isclose(new_state[0], 1.0)
    assert np.isclose(new_state[1], 1e-4)
    assert np.isclose(new_state[2], 1.0)
    assert np.isclose(new_state[3], -5.0)


def test_apply_jump_projection_shape_mismatch_raises():
    state = np.array([0.0, 1.0])
    jumps = np.array([0.1])

    raised = False
    try:
        apply_jump_projection(state, jumps, [None, None])
    except ValueError:
        raised = True

    assert raised
