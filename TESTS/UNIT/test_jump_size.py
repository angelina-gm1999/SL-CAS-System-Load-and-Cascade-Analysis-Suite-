import numpy as np

from slcascore.events.jump_size import (
    sample_jump_size,
    sample_jump_sizes,
)


def test_normal_distribution():
    spec = {"type": "normal", "params": {"mu": 5.0, "sigma": 0.0}}
    # sigma=0 makes it deterministic
    rng = np.random.default_rng(123)
    val = sample_jump_size(spec, rng)
    assert np.isclose(val, 5.0)


def test_logical_clipping():
    spec = {"type": "normal", "params": {"mu": 0.0, "sigma": 100.0},
            "clip": [-1.0, 1.0]}
    rng = np.random.default_rng(123)
    v = sample_jump_size(spec, rng)
    assert -1.0 <= v <= 1.0


def test_abs_option():
    spec = {"type": "normal", "params": {"mu": 0.0, "sigma": 1.0}, "abs": True}
    rng = np.random.default_rng(999)
    v = sample_jump_size(spec, rng)
    assert v >= 0.0


def test_fixed_value():
    spec = {"type": "fixed", "params": {"value": 7.5}}
    rng = np.random.default_rng(42)
    v = sample_jump_size(spec, rng)
    assert np.isclose(v, 7.5)


def test_uniform_bounds():
    spec = {"type": "uniform", "params": {"low": -2, "high": 5}}
    rng = np.random.default_rng(111)
    v = sample_jump_size(spec, rng)
    assert -2 <= v <= 5


def test_vectorized_sampling():
    specs = [
        {"type": "fixed", "params": {"value": 1.0}},
        {"type": "fixed", "params": {"value": -2.0}},
        {"type": "fixed", "params": {"value": 3.5}},
    ]
    rng = np.random.default_rng(0)
    out = sample_jump_sizes(specs, rng)
    assert np.allclose(out, [1.0, -2.0, 3.5])
