import numpy as np

from slcascore.transforms import TransformRegistry
from slcascore.observation import KpiDefinition, compute_kpi


def test_kpi_uses_inverse_transform():
    reg = TransformRegistry.default()

    # use strictly_positive (log) transform
    tr = reg.get("strictly_positive")

    # raw positive values
    x_raw = np.array([1.0, 2.0, 4.0])
    # model-space values
    y = tr.forward(x_raw)

    # weights for KPI: simple sum for now
    weights = np.array([1.0, 1.0, 1.0])
    kpi_def = KpiDefinition(
        name="sum_raw",
        transform_key="strictly_positive",
        weights=weights,
    )

    kpi_value = compute_kpi(y, kpi_def, reg)

    # KPI should equal sum of raw x, not sum of logs
    expected = float(np.sum(x_raw))
    assert abs(kpi_value - expected) < 1e-6
