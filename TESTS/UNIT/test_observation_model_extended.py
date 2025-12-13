import numpy as np

from slcascore.observation.model import ObservationModel
from slcascore.state.vector import StateVector


# --------------------------------------------------------------------
# Dummy Transform Registry
# --------------------------------------------------------------------

class DummyTransformRegistry:
    def __init__(self):
        self.registry = {}

    def register(self, name, transform):
        self.registry[name] = transform

    def get(self, name):
        return self.registry[name]


# --------------------------------------------------------------------
# Dummy Transform
# --------------------------------------------------------------------

class DummyTransform:
    name = "identity"

    def forward(self, x):
        return x

    def inverse(self, y):
        return y

    def jac_forward(self, x):
        return 1.0


# --------------------------------------------------------------------
# Dummy KPI + IndexMap
# --------------------------------------------------------------------

class DummyKpi:
    def __init__(self, id, node, var, transform_type="identity", formula=None):
        self.id = id
        self.source_node = node
        self.source_var = var
        self.transform_type = transform_type
        self.formula = formula


class DummyIndexMap:
    # StateVector wants this sometimes
    def __init__(self):
        self._dim = None

    def index_of(self, node, var):
        return var

    @property
    def dim(self):
        return self._dim

    # needed by some StateVector code
    def set_dim(self, n):
        self._dim = n


# --------------------------------------------------------------------
# TESTS
# --------------------------------------------------------------------

def test_observation_predict_and_noise():
    transforms = DummyTransformRegistry()
    transforms.register("identity", DummyTransform())

    kpi_specs = [
        DummyKpi("k1", "n1", 0),
        DummyKpi("k2", "n1", 1),
    ]

    index_map = DummyIndexMap()
    index_map.set_dim(2)

    model = ObservationModel(
        index_map=index_map,
        kpi_specs=kpi_specs,
        transforms=transforms,
        noise_rules={"k1": "identity", "k2": "identity"},
    )

    state_arr = np.array([1.0, 2.0])
    state = StateVector(state_arr, index_map)

    y = model.predict(state)
    assert np.allclose(y, np.array([1.0, 2.0]))

    R = model.noise(y)
    assert R.shape == (2, 2)
    assert R[0, 0] > 0
    assert R[1, 1] >= R[0, 0]


def test_sensor_softplus():
    transforms = DummyTransformRegistry()
    transforms.register("identity", DummyTransform())

    kpi_specs = [
        DummyKpi("kx", "n1", 0),
    ]

    index_map = DummyIndexMap()
    index_map.set_dim(1)

    model = ObservationModel(
        index_map=index_map,
        kpi_specs=kpi_specs,
        transforms=transforms,
        sensor_config={"kx": {"nonlinearity": "softplus"}},
    )

    state_arr = np.array([2.0])
    state = StateVector(state_arr, index_map)

    y = model.predict(state)

    # softplus(2) ≈ 2.1269 > 2
    assert y[0] > 2.0
