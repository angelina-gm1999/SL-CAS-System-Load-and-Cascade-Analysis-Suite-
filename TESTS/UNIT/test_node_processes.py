import numpy as np

from slcascore.dynamics.node_processes import OUParams, OUProcess


def test_ou_mean_reversion_direction():
    p = OUParams(theta=1.0, mu=10.0, sigma=0.0)  # no noise
    proc = OUProcess(p)

    x0 = np.array([0.0, 5.0, 15.0])
    dt = 0.1
    x1 = proc.step(x0, dt, rng=np.random.default_rng(123))

    # deterministic part check
    expected = x0 + p.theta * (p.mu - x0) * dt
    assert np.allclose(x1, expected)

    # elementwise direction check
    for i, x_old in enumerate(x0):
        if x_old < p.mu:
            assert x1[i] > x_old      # below mu move up
        elif x_old > p.mu:
            assert x1[i] < x_old      # above mu move down
        else:
            assert x1[i] == x_old     # exactly at mu: no drift


def test_ou_noise_scales_with_sigma_and_dt():
    p_small = OUParams(theta=0.0, mu=0.0, sigma=0.1)
    p_big = OUParams(theta=0.0, mu=0.0, sigma=1.0)

    proc_small = OUProcess(p_small)
    proc_big = OUProcess(p_big)

    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(43)

    x0 = np.zeros(1000)
    dt = 0.1

    x_small = proc_small.step(x0, dt, rng1)
    x_big = proc_big.step(x0, dt, rng2)

    std_small = np.std(x_small)
    std_big = np.std(x_big)

    assert std_big > std_small * 5.0


def test_ou_jacobian_is_constant_minus_theta():
    p = OUParams(theta=2.5, mu=0.0, sigma=0.0)
    proc = OUProcess(p)

    x = np.array([-1.0, 0.0, 5.0])
    J = proc.jacobian(x)

    assert np.allclose(J, -p.theta)
