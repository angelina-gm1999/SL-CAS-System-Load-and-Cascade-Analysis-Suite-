import numpy as np

from slcascore.state.node_state import NodeState
from slcascore.filtering.state_v2 import build_index_map, FilterStateV2
from slcascore.filtering.ekf_v2 import ekf_predict_v2, ekf_update_v2


def test_ekf_update_single_bucket():
    # Node A with 1 base bucket
    A = NodeState("supply", base_dim=1, derived_dim=0, stress_dim=0, latent_dim=0)
    A.base[0] = 0.2

    nodes = {"A": A}

    index_map, reverse = build_index_map(nodes)
    dim = len(reverse)

    mean = np.array([0.2])
    cov = np.eye(dim) * 0.5

    fs = FilterStateV2(mean=mean, cov=cov, index_map=index_map, reverse=reverse)

    # observe KPI that maps to base_0 = index 0
    obs_val = 0.8
    idx = index_map[("A", "base_0")]

    fs_post = ekf_update_v2(fs, obs_value=obs_val, obs_index=idx, noise_var=0.1)

    # posterior must move toward obs_val
    assert fs_post.mean[0] > 0.2
    assert fs_post.mean[0] < 0.8

    # covariance shrinks
    assert fs_post.cov[0, 0] < 0.5


def test_ekf_update_only_affects_target_bucket():
    A = NodeState("supply", base_dim=2, derived_dim=0, stress_dim=0, latent_dim=0)
    A.base[:] = [0.1, 0.9]

    nodes = {"A": A}
    index_map, reverse = build_index_map(nodes)

    mean = np.array([0.1, 0.9])
    cov = np.eye(2) * 0.3

    fs = FilterStateV2(mean, cov, index_map, reverse)

    # update only base_0
    idx = index_map[("A", "base_0")]

    fs_post = ekf_update_v2(
        fs,
        obs_value=0.5,
        obs_index=idx,
        noise_var=0.1
    )

    # base_0 should change
    assert fs_post.mean[idx] != 0.1

    # base_1 should remain unchanged
    idx1 = index_map[("A", "base_1")]
    assert fs_post.mean[idx1] == 0.9


def test_ekf_predict_identity():
    """
    Drift = zero, F = I, Q small → predict shouldn't blow anything up.
    """
    A = NodeState("supply", base_dim=1, derived_dim=0, stress_dim=0, latent_dim=0)
    A.base[0] = 0.4

    nodes = {"A": A}
    index_map, reverse = build_index_map(nodes)

    mean = np.array([0.4])
    cov = np.eye(1) * 0.2

    fs = FilterStateV2(mean, cov, index_map, reverse)

    # identity drift
    def drift_fn(x):
        return np.zeros_like(x)

    F = np.eye(1)
    Q = np.eye(1) * 1e-4

    fs_pred = ekf_predict_v2(fs, drift_fn=drift_fn, F=F, Q=Q, dt=1.0)

    # mean stays the same
    assert abs(fs_pred.mean[0] - 0.4) < 1e-12

    # covariance increases slightly
    assert fs_pred.cov[0, 0] > 0.2
