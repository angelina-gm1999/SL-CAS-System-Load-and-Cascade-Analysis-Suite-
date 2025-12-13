from slcascore.kpi.registry import KPI_REGISTRY

def test_kpi_registry_basic():
    assert KPI_REGISTRY.exists("load")
    spec = KPI_REGISTRY.get("load")
    assert spec.bucket == "base"
    assert spec.observable is True

def test_kpi_registry_bucket_query():
    base = KPI_REGISTRY.by_bucket("base")
    assert "load" in base
    assert "latency" in base

def test_kpi_registry_normalizer_runs():
    spec = KPI_REGISTRY.get("latency")
    v = spec.normalizer(100.0)
    assert 0.0 <= v <= 1.0

def test_kpi_registry_summary():
    summ = KPI_REGISTRY.summary()
    assert "load" in summ
    assert summ["load"]["observable"] is True
