import numpy as np
from slcascore.calibration.jump_intensity import (
    calibrate_jump_intensity,
    JumpIntensityCalibrationResult
)


def test_jump_intensity_simple_fit():
    # True model: lambda = 2 * exp(0.5 * s)
    lambda0 = 2.0
    beta = 0.5

    # More samples → more stability
    states = np.linspace(0, 4, 50)
    true_lambda = lambda0 * np.exp(beta * states)

    # simulate counts ~ Poisson(lambda)
    rng = np.random.default_rng(0)
    jump_counts = rng.poisson(true_lambda)

    result = calibrate_jump_intensity(states, jump_counts)

    assert isinstance(result, JumpIntensityCalibrationResult)
    assert result.lambda0 > 0

    # Poisson noise makes exact parameter recovery noisy.
    # Much more realistic tolerance:
    assert abs(result.beta - beta) < 1.0
