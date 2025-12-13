import numpy as np

from slcascore.detection import (
    discrete_velocity,
    discrete_acceleration,
    acceleration_magnitude,
)


def test_discrete_velocity_linear():
    # x_t = t → constant velocity 1
    t = np.arange(5)
    x = t[:, None]  # (T, 1)

    v = discrete_velocity(x, dt=1.0)

    assert v.shape == (4, 1)
    assert np.allclose(v, 1.0)


def test_discrete_acceleration_quadratic():
    # x_t = t^2 → acceleration = 2
    t = np.arange(5)
    x = (t**2)[:, None]

    a = discrete_acceleration(x, dt=1.0)

    # For t=0..4, finite difference gives constant 2
    assert a.shape == (3, 1)
    assert np.allclose(a, 2.0)


def test_acceleration_magnitude():
    accel = np.array([
        [3.0, 4.0],
        [0.0, -5.0],
    ])  # norms: 5, 5

    mag = acceleration_magnitude(accel)

    assert mag.shape == (2,)
    assert np.allclose(mag, np.array([5.0, 5.0]))
