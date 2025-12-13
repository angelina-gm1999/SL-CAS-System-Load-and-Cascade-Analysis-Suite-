import pytest
from slcascore.api_core.assemble import build_engine


def test_missing_obs_key_raises(ontology_bundle, run_config, rng):
    engine = build_engine(
        bundle=ontology_bundle,
        run_config=run_config,
        rng=rng,
    )

    bad_ingest = {"no_obs_here": []}

    with pytest.raises(Exception):
        engine.obs_model.parse(bad_ingest)


def test_obs_not_iterable_raises(ontology_bundle, run_config, rng):
    engine = build_engine(
        bundle=ontology_bundle,
        run_config=run_config,
        rng=rng,
    )

    bad_ingest = {"obs": "this is not iterable"}

    with pytest.raises(Exception):
        engine.obs_model.parse(bad_ingest)
