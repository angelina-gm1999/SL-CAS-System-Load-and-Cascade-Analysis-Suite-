import numpy as np

from slcascore.dynamics.nonlinearities import (
    phi_linear, dphi_linear,
    phi_tanh, dphi_tanh,
    phi_softplus, dphi_softplus,
    phi_capped, dphi_capped,
    phi_piecewise_threshold, dphi_piecewise_threshold
)

def numerical_derivative(func, x, eps=1e-6):
    return (func(x + eps) - func(x - eps)) / (2 * eps)


def test_linear():
    x = np.array([-3.0, 0.0, 2.0])
    assert np.allclose(phi_linear(x), x)
    assert np.allclose(dphi_linear(x), 1.0)


def test_tanh_jacobian():
    x = np.linspace(-3, 3, 7)
    num = numerical_derivative(phi_tanh, x)
    ana = dphi_tanh(x)
    assert np.allclose(num, ana, atol=1e-4)


def test_softplus_roundtrip():
    x = np.linspace(-5, 5, 11)
    num = numerical_derivative(phi_softplus, x)
    ana = dphi_softplus(x)
    assert np.allclose(num, ana, atol=1e-4, rtol=1e-4)


def test_capped():
    x = np.linspace(-3, 3, 7)
    y = phi_capped(x, lo=-2, hi=2)
    assert y.min() >= -2
    assert y.max() <= 2

    num = numerical_derivative(lambda z: phi_capped(z, lo=-2, hi=2), x)
    ana = dphi_capped(x, lo=-2, hi=2)
    assert np.allclose(num, ana, atol=1e-3)


def test_piecewise():
    x = np.array([-2.0, -1.0, 0.5, 2.0])
    y = phi_piecewise_threshold(x, thresh=0.0, low_slope=0.1, high_slope=1.0)
    assert y[0] == -0.2
    assert y[1] == -0.1
    assert y[2] == 0.5
    assert y[3] == 2.0

    ana = dphi_piecewise_threshold(x, thresh=0.0, low_slope=0.1, high_slope=1.0)
    assert np.allclose(ana, [0.1, 0.1, 1.0, 1.0])
