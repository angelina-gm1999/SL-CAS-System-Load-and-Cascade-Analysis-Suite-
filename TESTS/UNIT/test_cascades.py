import numpy as np
from slcascore.detection import first_passage_mc


def test_first_passage_mc_probabilities():
    rng = np.random.default_rng(42)

    # If sigma extremely small and mu positive,
    # probability of crossing upper bound is near 1.
    p = first_passage_mc(
        x0=0.0,
        mu=5.0,
        sigma=1e-6,
        lower=-10.0,
        upper=1.0,
        horizon=3,
        n_samples=50,
        rng=rng,
    )
    assert p > 0.8

    # If mu negative and sigma small, should hit lower side
    q = first_passage_mc(
        x0=0.0,
        mu=-5.0,
        sigma=1e-6,
        lower=-1.0,
        upper=10.0,
        horizon=3,
        n_samples=50,
        rng=rng,
    )
    assert q > 0.8
