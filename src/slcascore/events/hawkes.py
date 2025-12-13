from __future__ import annotations
import numpy as np


class HawkesProcess:
    """
    Minimal 1D Hawkes: 
        λ_t = base + alpha * exp(-beta * Δt_since_last)
    """

    def __init__(self, base: float, alpha: float, beta: float):
        self.base = base
        self.alpha = alpha
        self.beta = beta
        self.last_event_time = -np.inf

    def intensity(self, t: float) -> float:
        dt = t - self.last_event_time
        return self.base + self.alpha * np.exp(-self.beta * dt)

    def sample(self, t: float, dt: float, rng=None) -> int:
        if rng is None:
            rng = np.random.default_rng()
        lam = self.intensity(t)
        p = 1.0 - np.exp(-lam * dt)
        fired = int(rng.random() < p)
        if fired:
            self.last_event_time = t
        return fired
