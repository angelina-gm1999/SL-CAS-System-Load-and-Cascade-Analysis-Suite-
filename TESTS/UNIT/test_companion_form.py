import numpy as np
from slcascore.state.companion import build_companion_A, build_companion_M


def test_companion_A_shape_no_lags():
    n = 3
    A = np.eye(n)

    A_aug = build_companion_A(A, lag_ops=[])

    # no lags → dim = n*(L+1) = n
