import numpy as np

from slcascore.observation import build_diagonal_observation_noise


def test_noise_matrix_is_diagonal_and_scales_with_level():
    y = np.array([0.0, 10.0, -5.0])
    base_var = 0.1
    rel_var = 0.01

    R = build_diagonal_observation_noise(y, base_var=base_var, rel_var=rel_var)

    assert R.shape == (3, 3)

    # Off-diagonal should be zero
    assert np.allclose(R - np.diag(np.diag(R)), 0.0)

    # Diagonal entries should follow the formula
    expected_var = base_var + rel_var * np.abs(y)
    assert np.allclose(np.diag(R), expected_var)
