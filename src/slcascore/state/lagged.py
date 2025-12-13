from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .vector import StateVector
from .indexing import IndexMap


@dataclass(frozen=True)
class AugmentedState:
    """
    Augmented state vector in R^{(L+1)*n}.

    Blocks (each of dimension n):
        block 0 : s_t            (current)
        block 1 : s_{t-1}
        block 2 : s_{t-2}
        ...
        block L : s_{t-L}

    Implements the Markov companion form used by SL-CAS.
    """

    _values: np.ndarray        # shape ((L+1)*n,)
    index_map: IndexMap
    L: int                     # number of lags

    # ---------------------------------------------------------
    # Constructors
    # ---------------------------------------------------------

    @staticmethod
    def zeros(index_map: IndexMap, L: int) -> "AugmentedState":
        """Create augmented state filled with zeros."""
        if hasattr(index_map, "dim"):
            n = index_map.dim
        elif hasattr(index_map, "_index_to_coord"):
            n = len(index_map._index_to_coord)
        else:
            raise ValueError("IndexMap missing required attributes.")

        arr = np.zeros((L + 1) * n, dtype=float)
        return AugmentedState(arr, index_map, L)

    @staticmethod
    def from_current(state: StateVector, L: int) -> "AugmentedState":
        """Create augmented state with block0 = state and others = zeros."""
        if hasattr(state.index_map, "dim"):
            n = state.index_map.dim
        elif hasattr(state.index_map, "_index_to_coord"):
            n = len(state.index_map._index_to_coord)
        else:
            n = state.values.shape[0]

        arr = np.zeros((L + 1) * n, dtype=float)
        arr[:n] = state.values
        return AugmentedState(arr, state.index_map, L)

    # ---------------------------------------------------------
    # Block accessors
    # ---------------------------------------------------------

    @property
    def n(self) -> int:
        """
        Dimension of a single state block.

        Supports:
        - Real IndexMap with .dim
        - DummyIndexMap with _index_to_coord
        - Fallback via vector length
        """
        if hasattr(self.index_map, "dim"):
            return self.index_map.dim

        if hasattr(self.index_map, "_index_to_coord"):
            return len(self.index_map._index_to_coord)

        # Fallback: derive from vector length
        return self._values.shape[0] // (self.L + 1)

    @property
    def values(self) -> np.ndarray:
        """Return underlying vector (view)."""
        return self._values

    def block(self, k: int) -> StateVector:
        """Return the k-th lag block as a StateVector (0 = current)."""
        if not (0 <= k <= self.L):
            raise IndexError(f"Block {k} out of range [0, {self.L}]")

        n = self.n
        lo = k * n
        hi = lo + n
        return StateVector(self._values[lo:hi], self.index_map)

    def current(self) -> StateVector:
        return self.block(0)

    def lag(self, k: int) -> StateVector:
        return self.block(k)

    # ---------------------------------------------------------
    # Markov companion shift
    # ---------------------------------------------------------

    def shift_with(self, new_state: StateVector) -> "AugmentedState":
        """
        Perform shift:

            new.block0 = new_state
            new.block1 = old.block0
            ...
            new.blockL = old.block(L-1)
        """
        n = self.n
        old = self._values
        new = np.zeros_like(old)

        # block0 = new state
        new[:n] = new_state.values

        # blocks 1..L
        for k in range(1, self.L + 1):
            src_lo = (k - 1) * n
            src_hi = src_lo + n
            dst_lo = k * n
            dst_hi = dst_lo + n
            new[dst_lo:dst_hi] = old[src_lo:src_hi]

        return AugmentedState(new, self.index_map, self.L)
