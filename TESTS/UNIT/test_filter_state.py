import numpy as np
from slcascore.state.indexing import IndexMap
from slcascore.state.lagged import AugmentedState


def make_aug_state():
    # 3-dimensional state
    pairs = [("n1", "a"), ("n1", "b"), ("n1", "c")]

    # Build required structures for IndexMap
    coord_to_index = {p: i for i, p in enumerate(pairs)}
    index_to_coord = list(pairs)
    index_map = IndexMap(coord_to_index, index_to_coord)

    L = 1   # 1 lag → blocks: [current, lag1]
    n = index_map.dim

    # Allocate full augmented vector
    arr = np.zeros((L + 1) * n, dtype=float)

    # block 0 = current
    arr[:n] = np.array([1.0, 2.0, 3.0])

    # block 1 = lag
    arr[n:2*n] = np.array([0.5, 0.5, 0.5])

    # Construct REAL AugmentedState
    return AugmentedState(arr, index_map, L)

