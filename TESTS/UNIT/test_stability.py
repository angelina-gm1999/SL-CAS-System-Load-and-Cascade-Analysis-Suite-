import numpy as np

from slcascore.detection import spectral_radius, stability_score


def test_spectral_radius_diagonal_stable():
    # Eigenvalues: 0.5, 0.2
    J = np.array([
        [0.5, 0.0],
        [0.0, 0.2],
    ])

    rho = spectral_radius(J)
    assert np.isclose(rho, 0.5)

    score = stability_score(J)
    # 1 - 0.5 = 0.5 margin to instability
    assert np.isclose(score, 0.5)
    assert score > 0.0


def test_spectral_radius_diagonal_unstable():
    # Eigenvalues: 1.1, -0.9  → radius = 1.1
    J = np.array([
        [1.1, 0.0],
        [0.0, -0.9],
    ])

    rho = spectral_radius(J)
    assert np.isclose(rho, 1.1)

    score = stability_score(J)
    assert np.isclose(score, 1.0 - 1.1)  # -0.1
    assert score < 0.0


def test_spectral_radius_nonsymmetric_complex_eigs():
    # J = [[0, 1], [-2, 0]]
    # Eigenvalues are ± i * sqrt(2), radius = sqrt(2)
    J = np.array([
        [0.0, 1.0],
        [-2.0, 0.0],
    ])

    rho = spectral_radius(J)
    expected = np.sqrt(2.0)
    assert np.isclose(rho, expected, rtol=1e-6)


def test_spectral_radius_rejects_non_square():
    J = np.array([[1.0, 2.0, 3.0]])  # 1x3

    try:
        spectral_radius(J)
        raised = False
    except ValueError:
        raised = True

    assert raised
