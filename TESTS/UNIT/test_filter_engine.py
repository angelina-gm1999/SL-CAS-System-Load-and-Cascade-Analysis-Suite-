import numpy as np

from slcascore.state.node_state import NodeState
from slcascore.filtering.model_v2 import NodeMeasurementModelV2, MeasurementChannelV2
from slcascore.filtering.engine_v2 import FilteringEngineV2


def test_filter_engine_update_base_bucket():
    A = NodeState("supply", base_dim=1, derived_dim=0, stress_dim=0, latent_dim=0)
    A.base[0] = 0.1

    nodes = {"A": A}

    # measurement model: KPI "obs_load" → base_0 with noise=0.1
    mm = NodeMeasurementModelV2(
        channels={
            "obs_load": MeasurementChannelV2(bucket="base_0", noise_var=0.1)
        }
    )

    engine = FilteringEngineV2(
        nodes=nodes,
        measurement_models={"A": mm},
        dt=1.0,
        process_noise=1e-4,
    )

    # update observation
    engine.update({"A": {"obs_load": 0.9}})

    # base_0 should move closer to 0.9
    assert engine.nodes["A"].base[0] > 0.1
    assert engine.nodes["A"].base[0] < 0.9
