import numpy as np
from slcascore.kpi.derived import compute_derived

def test_derived_basic():
    base = {"base_0": 10.0}
    hist = {"base_0": np.array([8.0, 9.0, 10.0])}

    out = compute_derived(
        base_values=base,
        history=hist,
        output_dim=3,
        order={
            0: "slope",
            1: "rolling_mean",
            2: "delta",
        },
    )

    slope, mean, delta = out

    assert slope > 0
    assert mean == 9.0
    assert delta == 1.0
