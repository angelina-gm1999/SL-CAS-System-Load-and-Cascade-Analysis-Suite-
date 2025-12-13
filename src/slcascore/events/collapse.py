from __future__ import annotations
import numpy as np


class LogisticFatigueProfile:
    """
    Simple collapse curve:
        collapse_strength = 1 / (1 + exp(-k*(x - x0)))
    """

    def __init__(self, k: float = 5.0, x0: float = 0.0):
        self.k = k
        self.x0 = x0

    def value(self, x: float) -> float:
        x = float(x)
        return 1.0 / (1.0 + np.exp(-self.k * (x - self.x0)))
