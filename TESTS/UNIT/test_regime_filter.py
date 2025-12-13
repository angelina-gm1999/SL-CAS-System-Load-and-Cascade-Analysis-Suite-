import numpy as np

from slcascore.filtering.regime_filter import RegimeSwitchingEKF, RegimeState
from slcascore.filtering.filter_state import FilterState
from slcascore.state.vector import StateVector
from slcascore.state.lagged import AugmentedState
from slcascore.filtering.ekf import ExtendedKalmanFilter


# Dummy minimal obs + backbone + jacobian -----------------------------------
class DummyBackbone:
    def __init__(self, index_map):
        self.index_map = index_map

    def step(self, aug, controls, rng):
        return StateVector(aug.current().values.copy(), self.index_map)  # identity


def dummy_jac(aug):
    return np.eye(1)


class DummyObs:
    def predict(self, x):
        return x.copy()

    def jacobian(self, x):
        return np.eye(1)


class DummyIndexMap:
    @property
    def dim(self):
        return 1

    def index_of(self, node, var):
        return 0


# ---------------------------------------------------------------------------

def test_regime_switching_filter_basic():

    index_map = DummyIndexMap()
    backbone = DummyBackbone(index_map)
    obs_model = DummyObs()
    Q = np.array([[0.0]])

    ekf1 = ExtendedKalmanFilter(backbone, dummy_jac, obs_model, Q)
    ekf2 = ExtendedKalmanFilter(backbone, dummy_jac, obs_model, Q)

    A = np.array([[0.9, 0.1],
                  [0.2, 0.8]])

    filt = RegimeSwitchingEKF([ekf1, ekf2], A)

    # initial state = 0
    x0 = StateVector(np.array([0.0]), index_map)
    aug0 = AugmentedState.from_current(x0, L=0)
    f0 = FilterState(mean=aug0, cov=np.array([[1.0]]))

    regimes = filt.initialize(f0, np.array([0.7, 0.3]))

    # Predict
    regimes = filt.predict(regimes, dt=1.0)
    # Probabilities still sum to 1
    assert abs(sum(rs.prob for rs in regimes) - 1.0) < 1e-9

    # Update
    y_obs = np.array([0.0])
    regimes = filt.update(regimes, y_obs)

    # Posterior still normalized
    assert abs(sum(rs.prob for rs in regimes) - 1.0) < 1e-9

    # Probabilities should shift after HMM + update
    probs = np.array([rs.prob for rs in regimes])
    assert probs[0] != probs[1]
