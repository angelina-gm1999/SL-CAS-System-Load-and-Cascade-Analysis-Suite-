import numpy as np

from slcascore.events.intensity import (
    exponential_intensity,
    hawkes_accumulator_step,
    thinning_inhomogeneous_poisson,
)


# ---------------------------------------------------------
# Exponential intensity tests
# ---------------------------------------------------------

def test_exponential_intensity_scalar():
    lam = exponential_intensity(1.0, lambda0=0.1, beta=2.0)
    # expected = 0.1 * exp(2)
    assert np.isclose(lam, 0.1 * np.exp(2.0), atol=1e-6)


def test_exponential_intensity_vector():
    s = np.array([1.0, 2.0])
    beta = np.array([0.5, -0.1])
    lam = exponential_intensity(s, lambda0=0.2, beta=beta)
    expected = 0.2 * np.exp(0.5*1.0 + -0.1*2.0)
    assert np.isclose(lam, expected, atol=1e-6)


# ---------------------------------------------------------
# Hawkes accumulator tests
# ---------------------------------------------------------

def test_hawkes_accumulator_step_basic():
    k_next, lam = hawkes_accumulator_step(
        kernel_state=0.0,
        n_events=3,
        alpha=0.5,
        decay=1.0,
        dt=1.0,
        lambda0=0.2,
    )

    # kernel = 0*exp(-1) + 3*0.5 = 1
