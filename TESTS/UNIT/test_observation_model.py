import numpy as np

from slcascore.observation import ObservationModel


def test_observation_predict_and_jacobian():
    # H: map 3D state -> 2D observation
    H = np.array([[1.0, 0.0, 2.0],
                  [0.0, 1.0, -1.0]])
    model = ObservationModel(H=H)

    x = np.array([1.0, 2.0, 3.0])

    y = model.predict(x)
    expected = H @ x
    assert np.allclose(y, expected)

    J = model.jacobian(x)
    assert np.allclose(J, H)
    assert J.shape == H.shape

