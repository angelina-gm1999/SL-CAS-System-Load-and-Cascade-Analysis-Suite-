import numpy as np

from slcascore.filtering.jump_filter import JumpModel


def test_expected_jump_and_cov():
    dim = 3
    jump_size = np.array([1.0, 0.0, -2.0])
    jump_var = np.array([0.5, 0.2, 0.1])

    jm = JumpModel(jump_size, jump_var)

    lam = 0.4
    dt = 1.0

    EJ = jm.expected_jump(lam, dt)
    Qj = jm.jump_cov(lam, dt)

    # Expected jump: λ * dt * jump_size
    assert np.allclose(EJ, np.array([0.4, 0.0, -0.8]))

    # Covariance: λ * dt * diag(variance)
    expected_cov = np.diag([0.4*0.5, 0.4*0.2, 0.4*0.1])
    assert np.allclose(Qj, expected_cov)


def test_apply_observed_jump():
    jump_size = np.array([2.0, -1.0])
    jump_var = np.array([1.0, 1.0])
    jm = JumpModel(jump_size, jump_var)

    mean = np.array([10.0, 5.0])
    n = 3

    out = jm.apply_observed_jump(mean, n)
    assert np.allclose(out, mean + 3 * jump_size)

    # no events → no change
    out2 = jm.apply_observed_jump(mean, 0)
    assert np.allclose(out2, mean)
