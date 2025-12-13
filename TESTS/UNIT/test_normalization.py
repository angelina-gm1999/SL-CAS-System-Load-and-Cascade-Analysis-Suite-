import numpy as np
from slcascore.kpi.normalization import normalize

def test_load_normalization():
    assert normalize("load", 0.0) == 0.0
    assert normalize("load", 100.0) == 1.0
    assert 0.4 < normalize("load", 40.0) < 0.5

def test_latency_normalization():
    v = normalize("latency", 0.0)
    assert np.isclose(v, 0.0)
    v2 = normalize("latency", 200.0, {"scale": 100.0})
    assert 0.8 < v2 < 1.0

def test_variance_logistic_normalization():
    v = normalize("variance", 1.0)
    assert 0.4 < v < 0.6

def test_rate_normalization():
    assert normalize("error_rate", 0.0) == 0.0
    assert normalize("error_rate", 1.0) == 1.0
    assert normalize("error_rate", 2.0) == 1.0  # capped

def test_external_shock_normalization():
    assert 0.0 <= normalize("external_shock", -10) <= 0.2
    assert 0.8 <= normalize("external_shock", 10) <= 1.0
