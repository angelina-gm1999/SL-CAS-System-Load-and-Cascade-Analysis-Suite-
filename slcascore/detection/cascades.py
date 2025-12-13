from __future__ import annotations

import numpy as np


def first_passage_mc(
    x0: float,
    mu: float,
    sigma: float,
    lower: float,
    upper: float,
    horizon: int,
    n_samples: int = 200,
    rng: np.random.Generator | None = None,
) -> float:
    """
    Monte Carlo first-passage estimate for 1D node.

    Dynamics (simplified OU-style surrogate):
        x_{t+1} = x_t + mu + sigma * eps_t,   eps_t ~ N(0,1)

    Returns probability the process crosses [lower, upper]
    within given horizon.

    This is a stub — simulation layer replaces it later.
    """
    if rng is None:
        rng = np.random.default_rng()

    hits = 0

    for _ in range(n_samples):
        x = x0
        for _ in range(horizon):
            x = x + mu + sigma * rng.normal()
            if x <= lower or x >= upper:
                hits += 1
                break

    return hits / n_samples
