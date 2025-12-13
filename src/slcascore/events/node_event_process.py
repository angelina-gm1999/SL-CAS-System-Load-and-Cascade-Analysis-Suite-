from __future__ import annotations
import numpy as np

from slcascore.events.poisson import sample_poisson_jump
from slcascore.events.collapse import LogisticFatigueProfile


class NodeEventProcess:
    """
    Wraps jump process + collapse profile into something the backbone can call:
        (jump_delta, info) = step(state, dt, rng)
    """

    def __init__(self, lmbda: float, collapse: LogisticFatigueProfile):
        self.lmbda = lmbda
        self.collapse = collapse

    def step(self, x: np.ndarray, dt: float, rng=None):
        if rng is None:
            rng = np.random.default_rng()

        # 1) jump sampling
        jumps = sample_poisson_jump(self.lmbda, dt, rng)

        # 2) collapse severity based on stress level (mean across vector)
        stress = float(np.mean(x))
        severity = self.collapse.value(stress)

        # output: jump_delta (scalar) and info dict
        return severity * jumps, {
            "stress": stress,
            "jumps": jumps,
            "severity": severity,
        }
