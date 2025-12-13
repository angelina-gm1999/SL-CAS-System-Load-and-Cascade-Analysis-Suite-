import numpy as np

from slcascore.state.indexing import IndexMap
from slcascore.state.vector import StateVector
from slcascore.state.lagged import AugmentedState
from slcascore.filtering import FilterState, ExtendedKalmanFilter
from slcascore.observation import ObservationModel


class DummyBackbone:
    """
    Minimal backbone for EKF sanity:
      x_{t+1} = x_t      (identity dynamics, no control, no noise)
    """

    def __init__(self, index_map: IndexMap):
        self.index_map = index_map

    def step(self, aug_state: AugmentedState, controls, rng) -> StateVector:
        # Just return current state as-is
        cur = aug_state.current().values
        return StateVector(cur.copy(), self.index_map)


def dummy_jacobian(aug_state: AugmentedState) -> np.ndarray:
    """Jacobian for identity dynamics: F_t = I."""
    n = aug_state.index_map.dim
    return np.eye(n)


def make_index_map_1d() -> IndexMap:
    pairs = [("n1", "x")]
    coord_to_index = {p: i for i, p in enumerate(pairs)}
    index_to_coord = list(pairs)
    return IndexMap(coord_to_index, index_to_coord)


def test_ekf_predict_update_moves_toward_observation_and_reduces_cov():
    index_map = make_index_map_1d()

    # Observation: y = x, 1D
    H = np.array([[1.0]])
    obs_model = ObservationModel(H=H)

    # Backbone + jacobian
    backbone = DummyBackbone(index_map=index_map)
    Q = np.array([[0.01]])  # small process noise

    ekf = ExtendedKalmanFilter(
        backbone=backbone,
        jacobian_fn=dummy_jacobian,
        obs_model=obs_model,
        Q=Q,
        base_var=0.1,
        rel_var=0.0,
    )

    # Initial state: x0 = 0, P0 = 1
    x0 = np.array([0.0])
    P0 = np.array([[1.0]])

    # Build augmented state from current
    x0_sv = StateVector(x0, index_map)
    aug0 = AugmentedState.from_current(x0_sv, L=0)

    f0 = FilterState(mean=aug0, cov=P0)

    # One observation at y = 1.0
    y_obs = np.array([1.0])

    # EKF predict + update
    f_pred = ekf.predict(f0, controls=None, rng=np.random.default_rng(123))
    f_new = ekf.update(f_pred, y_obs)

    # Sanity: dimensions
    assert f_pred.current_mean().shape == (1,)
    assert f_new.current_mean().shape == (1,)

    # Covariance should shrink after update
    assert np.linalg.det(f_new.cov) < np.linalg.det(f_pred.cov)

    # Posterior mean should be closer to observation than prior
    x_pred = f_pred.current_mean()[0]
    x_new = f_new.current_mean()[0]
    assert abs(x_new - y_obs[0]) < abs(x_pred - y_obs[0])
