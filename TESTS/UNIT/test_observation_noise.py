import numpy as np

from slcascore.observation.noise import (
    noise_identity,
    noise_log,
    noise_logit,
    sensor_saturation_noise,
    sensor_softplus_noise,
    observation_noise,
)


def test_noise_identity_basic():
    y = np.array([1.0, -2.0])
    R = noise_identity(y, base_var=1e-3, scale=1e-2)
    # var = base + scale*abs(y)
    expected = np.array([1e-3 + 1e-2*1.0, 1e-3 + 1e-2*2.0])
    assert np.allclose(np.diag(R), expected)


def test_noise_log():
    y = np.array([0.0, 1.0])
    R = noise_log(y, base_var=1e-4, scale=1e-2)
    expected = 1e-4 + 1e-2*np.exp(y)
    assert np.allclose(np.diag(R), expected)


def test_noise_logit():
    y = np.array([-2.0, 2.0])
    R = noise_logit(y, base_var=1e-4, scale=1e-2)
    p = 1/(1+np.exp(-y))
    expected = 1e-4 + 1e-2*p*(1-p)
    assert np.allclose(np.diag(R), expected)


def test_sensor_saturation():
    y = np.array([0.1, 0.9])
    R = sensor_saturation_noise(y, lower=0.0, upper=1.0, base_var=1e-3, inflation=10.0)
    diag = np.diag(R)
    # closer to edge → larger variance
    assert diag[0] < diag[1]


def test_softplus_noise():
    y = np.array([0.0, 2.0])
    R = sensor_softplus_noise(y, base_var=1e-3, scale=1.0)
    soft = np.log1p(np.exp(np.abs(y)))
    expected = 1e-3 + soft
    assert np.allclose(np.diag(R), expected)


def test_observation_noise_router():
    y = np.array([0.5, -0.1])
    R1 = observation_noise(y, rule="identity", base_var=1e-3, scale=1e-2)
    R2 = noise_identity(y, base_var=1e-3, scale=1e-2)
    assert np.allclose(R1, R2)
