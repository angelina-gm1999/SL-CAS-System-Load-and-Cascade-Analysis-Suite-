import numpy as np

from slcascore.detection.domain_levels import (
    compute_domain_score,
    classify_domain_level,
    detect_domain_level,
)


def test_compute_domain_score_basic():
    metrics = {
        "pressure": 0.5,
        "acceleration": 0.0,
        "volatility": 0.5,
        "instability": 1.0,
        "cascade_risk": 0.2,
    }

    s = compute_domain_score(metrics)
    assert 0 <= s <= 1
    assert isinstance(s, float)


def test_classify_domain_level():
    assert classify_domain_level(0.05) == "L1"
    assert classify_domain_level(0.30) == "L2"
    assert classify_domain_level(0.50) == "L3"
    assert classify_domain_level(0.70) == "L4"
    assert classify_domain_level(0.95) == "L5"


def test_detect_domain_level():
    metrics = {"pressure": 0.9, "instability": 0.9}
    out = detect_domain_level(metrics)

    assert "score" in out
    assert "level" in out
    assert out["level"] in {"L1", "L2", "L3", "L4", "L5"}
