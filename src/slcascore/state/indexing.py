from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Sequence, Any


StateCoord = Tuple[str, str]
"""
Canonical coordinate identifier in model space.

(node_id, state_var_id), e.g. ("production.workcenters", "load").
"""


@dataclass(frozen=True)
class IndexMap:
    """
    Bidirectional mapping between semantic coordinates (node_id, state_var_id)
    and flat vector indices 0..n-1.

    This is the concrete implementation of the index map

        I : (node_id, state_var) -> {0, ..., n-1}

    used to define the ordering of the canonical state vector s_t.

    Design choices
    --------------
    - Indices are 0-based (Pythonic, matches numpy).
    - Ordering is deterministic:
        * nodes are traversed in the order they are given;
        * within each node, state_vars are traversed in the order they appear.
    - No implicit sorting: if you want sorted nodes, sort before building the map.

    This keeps the mapping stable across runs given the same ontology bundle.
    """

    _coord_to_index: Dict[StateCoord, int]
    _index_to_coord: List[StateCoord]

    @property
    def dim(self) -> int:
        """Total dimension n of the state vector."""
        return len(self._index_to_coord)

    def index_of(self, node_id: str, state_var_id: str) -> int:
        """
        Return the flat index of (node_id, state_var_id) in [0, n-1].

        Raises:
            KeyError if the coordinate is not registered.
        """
        key = (node_id, state_var_id)
        try:
            return self._coord_to_index[key]
        except KeyError as exc:
            raise KeyError(f"Unknown state coordinate {key!r}") from exc

    def coord_of(self, index: int) -> StateCoord:
        """
        Return (node_id, state_var_id) for a given flat index.

        Raises:
            IndexError if index is outside [0, n-1].
        """
        if index < 0 or index >= self.dim:
            raise IndexError(
                f"Index {index} out of bounds for state dimension {self.dim}"
            )
        return self._index_to_coord[index]

    def indices_for_node(self, node_id: str) -> List[int]:
        """
        Return the list of indices belonging to a given node_id, in order.

        Useful for:
        - extracting node-specific subvectors from s_t,
        - building block structures in Jacobians,
        - aggregating diagnostics per node.
        """
        result: List[int] = []
        for idx, (nid, _) in enumerate(self._index_to_coord):
            if nid == node_id:
                result.append(idx)
        return result

    def coords(self) -> List[StateCoord]:
        """
        Return the full list of coordinates in index order.

        The i-th element corresponds to index i.
        """
        # return a copy to avoid accidental mutation
        return list(self._index_to_coord)

    def contains_coord(self, node_id: str, state_var_id: str) -> bool:
        """Return True if (node_id, state_var_id) is in the map."""
        return (node_id, state_var_id) in self._coord_to_index

    @classmethod
    def from_nodes(cls, nodes: Sequence[Any]) -> "IndexMap":
        """
        Build an IndexMap from a sequence of node-like objects.

        Expected node interface (duck-typed, no hard dependency on ontology classes):
            node.node_id: str
            node.state_vars: iterable of objects with attribute .id: str

        This lets us use OntologyBundle.nodes in production and simple dummy
        node types in tests, without wiring to the concrete Pydantic models.
        """
        coord_to_index: Dict[StateCoord, int] = {}
        index_to_coord: List[StateCoord] = []

        next_index = 0

        for node in nodes:
            node_id = getattr(node, "node_id", None)
            if node_id is None:
                raise ValueError(f"Node {node!r} has no 'node_id' attribute")

            state_vars = getattr(node, "state_vars", None)
            if state_vars is None:
                raise ValueError(f"Node {node_id!r} has no 'state_vars' attribute")

            # Respect ontology order of state_vars
            for sv in state_vars:
                sv_id = getattr(sv, "id", None)
                if sv_id is None:
                    raise ValueError(
                        f"State var on node {node_id!r} is missing 'id' attribute: {sv!r}"
                    )

                coord: StateCoord = (node_id, sv_id)

                if coord in coord_to_index:
                    raise ValueError(
                        f"Duplicate state coordinate {coord!r} in nodes definition"
                    )

                coord_to_index[coord] = next_index
                index_to_coord.append(coord)
                next_index += 1

        return cls(coord_to_index, index_to_coord)

