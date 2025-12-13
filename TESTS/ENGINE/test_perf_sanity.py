from __future__ import annotations

import time


def test_perf_sanity_small(ontology_bundle, run_config, rng):
    from slcascore.api_core.assemble import build_engine

    engine = build_engine(
        bundle=ontology_bundle,
        run_config=run_config,
        rng=rng,
    )

    t0 = time.perf_counter()
    for _ in range(5):
        traj = engine.run_once(steps=run_config.horizon_steps)
        assert len(traj) == run_config.horizon_steps
    dt = time.perf_counter() - t0

    # Not a hard benchmark. Just "this didn't hang or explode".
    assert dt < 5.0
