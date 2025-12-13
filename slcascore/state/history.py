from __future__ import annotations
import numpy as np


class RollingHistory:
    """
    Fixed-size circular buffer for KPI values.
    Used for:
        - variance windows
        - acceleration (2nd differences)
        - stress indicators

    Stores arrays of dimension (dim) over last (window) ticks.
    """

    def __init__(self, dim: int, window: int):
        self.dim = dim
        self.window = window
        self.buffer = np.zeros((window, dim), dtype=float)
        self.index = 0
        self.full = False

    def push(self, x: np.ndarray):
        x = np.asarray(x, dtype=float)
        if x.shape[0] != self.dim:
            raise ValueError(f"History push dimension mismatch: expected {self.dim}, got {x.shape[0]}")

        self.buffer[self.index] = x
        self.index = (self.index + 1) % self.window
        if self.index == 0:
            self.full = True

    def get(self) -> np.ndarray:
        """
        Returns buffer in correct time-order:
        oldest → newest
        """
        if not self.full:
            return self.buffer[:self.index]
        return np.vstack([self.buffer[self.index:], self.buffer[:self.index]])

    def last(self) -> np.ndarray:
        """
        Get most recent entry.
        """
        i = (self.index - 1) % self.window
        return self.buffer[i]
