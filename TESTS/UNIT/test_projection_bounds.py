import numpy as np
from slcascore.events.projection import enforce_support_bounds


def test_enforce_support_bounds_clips_correctly():
    x = np.array([-0.5, 0.2, 1.2, 0.8, 0.0, 1.0, 2.0])
    x_clipped = enforce_support_bounds(x)
    assert np.all(x_clipped >= 0.0)
    assert np.all(x_clipped <= 1.0)
    assert np.isclose(x_clipped[1], 0.2)
    assert np.isclose(x_clipped[3], 0.8)
    assert np.isclose(x_clipped[5], 1.0)


def test_enforce_support_bounds_noop_within_bounds():
    x = np.linspace(0.0, 1.0, 10)
    clipped = enforce_support_bounds(x)
    assert np.allclose(x, clipped)
