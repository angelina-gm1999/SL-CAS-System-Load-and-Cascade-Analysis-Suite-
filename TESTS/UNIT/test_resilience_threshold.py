import numpy as np
from slcascore.calibration.resilience_threshold import (
    calibrate_resilience_threshold,
    ResilienceThresholdResult,
)


def test_resilience_threshold_basic():
    rng = np.random.default_rng(0)

    # True threshold ~ 5.0
    tau = 5.0
    alpha = 1.5

    states = np.linspace(0, 10, 200)
    logits = alpha * (states - tau)
    probs = 1.0 / (1.0 + np.exp(-logits))

    collapse = rng.binomial(1, probs)

    result = calibrate_resilience_threshold(states, collapse)

    assert isinstance(result, ResilienceThresholdResult)
    assert result.success is True
    assert abs(result.threshold - tau) < 1.5
    assert abs(result.slope - alpha) < 2.0
