import numpy as np

from slcascore.detection.cascade_severity import (
    compute_cascade_score,
    classify_cascade,
    cascade_severity,
)


def test_compute_cascade_score():
    metrics = {
        "cascade_prob": 0.8,
        "mean_size": 0.5,
        "mean_depth": 0.4,
        "p_big": 0.1,
    }

    s = compute_cascade_score(metrics)
    assert 0 <= s <= 1
    assert isinstance(s, float)


def test_classify_cascade_levels():
    assert classify_cascade(0.05) == "C1"
    assert classify_cascade(0.25) == "C2"
    assert classify_cascade(0.50) == "C3"
    assert classify_cascade(0.70) == "C4"
    assert classify_cascade(0.90) == "C5"


def test_cascade_severity_wrapper():
    metrics = {"cascade_prob": 0.9}
    out = cascade_severity(metrics)
    assert "score" in out
    assert "level" in out
    assert out["level"] in {"C1","C2","C3","C4","C5"}
