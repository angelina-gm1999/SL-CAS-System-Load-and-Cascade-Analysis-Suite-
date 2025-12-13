from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple, List

import numpy as np

from .indexing import IndexMap


@dataclass(frozen=True)
class StateVector:
    """
    Canonical state vector in model space (R^n).

    This is the base (non-augmented) state. It wraps a numpy array of shape (n,),
    where n = index_map.dim.

    SL-CAS requires:
      - deterministic ordering from IndexMap
      - vectorized operations
      - ergonomic access to per-node slices
      - immutability at the object level, but underlying numpy array is mutable
        for performance (consistent with SDE/filters)
    """

    _values: np.ndarray
    index_map: IndexMap

    @staticmethod
    def zeros(index_map: IndexMap) -> "StateVector":
        """Create a zero state of dimension n."""
        return StateVector(np.zeros(index_map.dim, dtype=float), index_map)

    @staticmethod
    def from_array(arr: Iterable[float], index_map: IndexMap) -> "StateVector":
        """Wrap an iterable or array-like as a StateVector."""
        arr = np.asarray(arr, dtype=float)
        if arr.shape != (index_map.dim,):
            raise ValueError(
                f"StateVector expects shape {(index_map.dim,)}, got {arr.shape}"
            )
        return StateVector(arr.copy(), index_map)

    @property
    def values(self) -> np.ndarray:
        """
        Direct access to underlying numpy array.

        Returns a *view*, not a copy.
        Mutating this is allowed by design (filters/dynamics need speed).
        """
        return self._values

    def copy(self) -> "StateVector":
        """Return a deep copy."""
        return StateVector(self._values.copy(), self.index_map)

    # ----------------------------------------
    # Index access
    # ----------------------------------------

    def __getitem__(self, key):
        """
        Access in three forms:
          - integer index: s[i]
          - (node_id, var_id): s[node_id, var_id]
        """
        # Case 1: integer index
        if isinstance(key, int):
            return self._values[key]

        # Case 2: (node_id, var_id)
        if isinstance(key, tuple) and len(key) == 2:
            node_id, var_id = key
            idx = self.index_map.index_of(node_id, var_id)
            return self._values[idx]

        raise KeyError(f"Invalid key {key}. Use int or (node_id, var_id).")

    def __setitem__(self, key, value):
        """
        Set a value in the same style as __getitem__.

        Allowed because the underlying vector supports mutability.
        """
        if isinstance(key, int):
            self._values[key] = value
            return

        if isinstance(key, tuple) and len(key) == 2:
            node_id, var_id = key
            idx = self.index_map.index_of(node_id, var_id)
            self._values[idx] = value
            return

        raise KeyError(f"Invalid key {key}. Use int or (node_id, var_id).")

    # ----------------------------------------
    # Convenience: per-node slices
    # ----------------------------------------

    def slice_for_node(self, node_id: str) -> np.ndarray:
        """
        Return a *view* (not a copy) of the coordinates belonging to node_id.
        """
        idxs = self.index_map.indices_for_node(node_id)
        return self._values[idxs]

    # ----------------------------------------
    # Vector ops
    # ----------------------------------------

    def __add__(self, other: "StateVector") -> "StateVector":
        self._assert_same_map(other)
        return StateVector(self._values + other._values, self.index_map)

    def __sub__(self, other: "StateVector") -> "StateVector":
        self._assert_same_map(other)
        return StateVector(self._values - other._values, self.index_map)

    def __mul__(self, scalar: float) -> "StateVector":
        return StateVector(self._values * scalar, self.index_map)

    def __rmul__(self, scalar: float) -> "StateVector":
        return self.__mul__(scalar)

    # ----------------------------------------
    # Helpers
    # ----------------------------------------

    def _assert_same_map(self, other: "StateVector"):
        if self.index_map is not other.index_map:
            raise ValueError("StateVectors must share the same IndexMap to operate.")

    def norm(self) -> float:
        """Euclidean norm."""
        return float(np.linalg.norm(self._values))
