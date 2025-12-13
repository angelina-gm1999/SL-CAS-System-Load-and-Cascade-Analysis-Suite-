import numpy as np

from slcascore.filtering.kalman import KalmanFilter
from slcascore.filtering import FilterState
from slcascore.state.lagged import AugmentedState
from slcascore.state.indexing import IndexMap


def setup_aug_state(x):
    # We want 2-dimensional state for this KF test
    pairs = [("n1", "a"), ("n1", "b")]

    # Build index map
    coord_to_index = {p: i for i, p in enumerate(pairs)}
    index_to_coord = list(pairs)
    index_map = IndexMap(coord_to_index, index_to_coord)

    L = 0   # NO LAGS for KF
    n = index_map.dim

    # Allocate augmented vector
    arr = np.zeros((L + 1) * n, dtype=float)
    arr[:n] = x  # block 0 = current state

    # Construct the real AugmentedState
    return AugmentedState(arr, index_map, L)



def test_kalman_predict_update_cycle():
    A = np.array([[1.0, 1.0],
                  [0.0, 1.0]])

    H = np.array([[1.0, 0.0]])
    Q = np.eye(2) * 0.01

    kf = KalmanFilter(A=A, H=H, Q=Q)

    # Initial state
    x0 = np.array([0.0, 1.0])
    P0 = np.eye(2)

    aug0 = setup_aug_state(x0)
    f0 = FilterState(mean=aug0, cov=P0)

    # Fake one observation
    y_obs = np.array([1.2])
    R = np.array([[0.1]])

    # Predict → Update
    f_pred = kf.predict(f0)
    f_new = kf.update(f_pred, y_obs, R)

    # Basic sanity checks
    assert f_pred.current_mean().shape == (2,)
    assert f_new.current_mean().shape == (2,)

    # Covariance must reduce after update
    assert np.linalg.det(f_new.cov) < np.linalg.det(f_pred.cov)

    # Update moved state toward observation
    assert abs(f_new.current_mean()[0] - y_obs[0]) < abs(f_pred.current_mean()[0] - y_obs[0])
