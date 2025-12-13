from __future__ import annotations
import numpy as np


class RegimeChain:
    """
    Simple hidden Markov chain for regime switching.

    z_t ∈ {0, 1, ..., K-1}
    Transition matrix T is K x K, rows = previous regime, cols = next regime.
    """

    def __init__(self, transition_matrix: np.ndarray, initial_probs: np.ndarray):
        T = np.asarray(transition_matrix, float)
        pi0 = np.asarray(initial_probs, float)

        if T.shape[0] != T.shape[1]:
            raise ValueError("Transition matrix must be square K x K.")

        K = T.shape[0]

        if pi0.shape[0] != K:
            raise ValueError("Initial probabilities must match regime count.")

        # Normalize
        T = T / T.sum(axis=1, keepdims=True)
        pi0 = pi0 / pi0.sum()

        self.K = K
        self.T = T
        self.pi0 = pi0

    def sample_initial(self):
        return np.random.choice(self.K, p=self.pi0)

    def sample_next(self, z_prev: int):
        return np.random.choice(self.K, p=self.T[z_prev])


class RegimeParameters:
    """
    Stores regime-specific dynamic parameters, e.g. for OU or CIR.

    Example:
        mu = [mu_0, mu_1, ...]
        rho = [rho_0, rho_1, ...]
        sigma = [sig_0, sig_1, ...]

    For multivariate, store per-regime vectors/matrices.
    """

    def __init__(self, mu, rho, sigma):
        self.mu = list(mu)
        self.rho = list(rho)
        self.sigma = list(sigma)

        K = len(self.mu)
        if len(self.rho) != K or len(self.sigma) != K:
            raise ValueError("mu, rho, sigma must have same length (#regimes).")

        self.K = K

    def get(self, z: int):
        return self.mu[z], self.rho[z], self.sigma[z]


def apply_regime_dynamics(s_t, z_t, regime_params, dt=1.0):
    """
    Apply regime-specific OU dynamics:

        s_{t+1} = (1 - rho_z*dt) * s_t + rho_z*dt * mu_z + sigma_z * sqrt(dt) * eps

    This is just an example. Later you can swap for arbitrary node models.
    """
    mu_z, rho_z, sigma_z = regime_params.get(z_t)

    eps = np.random.randn(*np.shape(s_t))

    return (1 - rho_z * dt) * s_t + (rho_z * dt) * mu_z + sigma_z * np.sqrt(dt) * eps
