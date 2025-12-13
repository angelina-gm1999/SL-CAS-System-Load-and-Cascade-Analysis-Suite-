import numpy as np

from slcascore.calibration.noise_calibration import (
    calibrate_noise,
    NoiseCalibrationResult,
)


def test_noise_calibration_simple():
    # 2 KPIs, 3 timesteps
    obs = [
        np.array([1.0, 2.0]),
        np.array([1.2, 1.8]),
        np.array([0.9, 2.1]),
    ]

    preds = [
        np.array([1.1, 1.9]),
        np.array([1.0, 2.0]),
        np.array([1.0, 2.0]),
    ]

    kpi_ids = ["k1", "k2"]

    result = calibrate_noise(obs, preds, kpi_ids)

    assert isinstance(result, NoiseCalibrationResult)

    # R must be diagonal 2x2
    assert result.R.shape == (2, 2)
    assert np.allclose(result.R, np.diag(np.diag(result.R)))

    # per-kpi var must match length
    assert set(result.per_kpi_var.keys()) == {"k1", "k2"}

    # base_var should be > 0 due to min_var > 0
    assert result.base_var > 0

    # ensure relative variance is non-negative
    assert result.rel_var >= 0


def test_noise_calibration_min_var_enforced():
    # obs and pred identical → zero residual → min_var kicks in
    obs = [np.array([3.0])]
    preds = [np.array([3.0])]
    kpi_ids = ["k"]

    result = calibrate_noise(obs, preds, kpi_ids, min_var=1e-4)

    assert result.R.shape == (1, 1)
    assert result.R[0, 0] == 1e-4
    assert result.base_var == 1e-4


def test_noise_calibration_raises_on_mismatch():
    obs = [np.array([1.0])]
    preds = []  # mismatch length
    kpi_ids = ["k"]

    try:
        calibrate_noise(obs, preds, kpi_ids)
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_noise_calibration_raises_on_empty():
    obs = []
    preds = []
    kpi_ids = []

    try:
        calibrate_noise(obs, preds, kpi_ids)
        assert False, "Expected ValueError"
    except ValueError:
        pass
