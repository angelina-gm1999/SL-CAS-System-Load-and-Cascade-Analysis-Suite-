from __future__ import annotations
import numpy as np


def poisson_intensity(lambda_base: float) -> float:
    return float(max(lambda_base, 0.0))


def sample_poisson_jump(lmbda: float, dt: float, rng=None) -> int:
    if rng is None:
        rng = np.random.default_rng()
    # probability of >=1 event in interval dt
    p = 1.0 - np.exp(-lmbda * dt)
    return int(rng.random() < p)
