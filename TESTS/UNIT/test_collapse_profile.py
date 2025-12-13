import numpy as np

from slcascore.events.collapse_profile import (
    update_fatigue,
    logistic_collapse_level,
    discrete_collapse_regime,
)


def test_update_fatigue_basic_decay_and_alpha():
    fatigue = np.array([0.0, 1.0])
    jumps = np.array([2.0, -1.0])

    node_specs = [
        {"collapse_profile": {"alpha": 0.5, "decay": 1.0}},
        {"collapse_profile": {"alpha": 1.0, "decay": 0.5}},
    ]

    new_f = update_fatigue(fatigue, jumps, node_specs, dt=1.0)

    # node 0: 1.0 * 0 + 0.5*|2| = 1.0
    assert np.isclose(new_f[0], 1.0)

    # node 1: 0.5*1 + 1.0*| -1 | = 0.5 + 1 = 1.5
    assert np.isclose(new_f[1], 1.5)


def test_update_fatigue_default_profile():
    fatigue = np.array([1.0])
    jumps = np.array([0.0])

    node_specs = [  # no collapse_profile
        {}
    ]

    new_f = update_fatigue(fatigue, jumps, node_specs, dt=1.0)

    # with tau=10, decay ~ exp(-0.1) ~ 0.904837
    assert 0.8 < new_f[0] < 1.0


def test_logistic_collapse_level_monotonic():
    fatigue = np.array([0.0, 1.0, 2.0])
    node_specs = [
        {"collapse_profile": {"logistic_k": 2.0, "logistic_mid": 1.0}},
        {"collapse_profile": {"logistic_k": 2.0, "logistic_mid": 1.0}},
        {"collapse_profile": {"logistic_k": 2.0, "logistic_mid": 1.0}},
    ]

    level = logistic_collapse_level(fatigue, node_specs)

    assert 0.0 <= level[0] < level[1] < level[2] <= 1.0


def test_discrete_collapse_regime_default_threshold():
    collapse_level = np.array([0.1, 0.6])
    node_specs = [{}, {}]  # no profile → default threshold 0.5

    regimes = discrete_collapse_regime(collapse_level, node_specs)

    assert regimes[0] == 0
    assert regimes[1] == 1


def test_discrete_collapse_regime_custom_thresholds():
    collapse_level = np.array([0.1, 0.4, 0.8])
    node_specs = [
        {"collapse_profile": {"regime_thresholds": [0.3, 0.7]}},
        {"collapse_profile": {"regime_thresholds": [0.3, 0.7]}},
        {"collapse_profile": {"regime_thresholds": [0.3, 0.7]}},
    ]

    regimes = discrete_collapse_regime(collapse_level, node_specs)

    # thresholds [0.3, 0.7]
    # 0.1 -> regime 0
    # 0.4 -> regime 1
    # 0.8 -> regime 2
    assert regimes[0] == 0
    assert regimes[1] == 1
    assert regimes[2] == 2
