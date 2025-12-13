import numpy as np

from slcascore.filtering.diagnostics import (
    innovation_stats,
    log_likelihood,
    normalized_residual,
)


def test_innovation_stats_basic():
    innov = np.array([1.0, -2.0])
    S = np.eye(2)

    out = innovation_stats(innov, S)

    assert out["dof"] == 2
    assert np.isclose(out["squared_norm"], 1.0**2 + (-2.0)**2)
    assert np.isclose(out["mahalanobis"], 5.0)  # identity S → same as squared_norm


def test_log_likelihood_matches_known_gaussian():
    innov = np.array([0.0])
    S = np.array([[1.0]])

    ll = log_likelihood(innov, S)

    expected = -0.5 * np.log(2 * np.pi)  # standard normal at zero
    assert np.isclose(ll, expected)


def test_normalized_residual_identity():
    innov = np.array([3.0, -1.0])
    S = np.eye(2)

    r = normalized_residual(innov, S)

    assert np.allclose(r, innov)


def test_normalized_residual_nontrivial_cov():
    innov = np.array([1.0, 0.0])
    S = np.array([[4.0, 0.0],
                  [0.0, 9.0]])

    r = normalized_residual(innov, S)
    # Divide components by sqrt of diagonal entries
    expected = np.array([1.0 / 2.0, 0.0 / 3.0])

    assert np.allclose(r, expected)
