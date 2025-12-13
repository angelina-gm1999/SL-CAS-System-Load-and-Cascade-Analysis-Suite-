from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any

import numpy as np


@dataclass(frozen=True)
class OUParams:
    """
    Parameters for Ornstein–Uhlenbeck (mean-reverting) process:

        dX_t = theta * (mu - X_t) dt + sigma dW_t

    This is the canonical "pulled back to mean" node-level dynamic.
    """
    theta: float   # speed of mean reversion
    mu: float      # long-run mean
    sigma: float   # diffusion (noise intensity)


class OUProcess:
    """
    Simple Euler–Maruyama discretization of OU for a node (or block).

    Works elementwise on a numpy array of state coordinates.
    """

    def __init__(self, params: OUParams):
        self.params = params

    def step(
        self,
        x: np.ndarray,
        dt: float,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """
        One Euler–Maruyama step:

            X_{t+dt} = X_t + theta (mu - X_t) dt + sigma * sqrt(dt) * N(0,1)

        x can be scalar or vector; noise is i.i.d.
        """
        if rng is None:
            rng = np.random.default_rng()

        x = np.asarray(x, dtype=float)
        p = self.params
        drift = p.theta * (p.mu - x) * dt
        diffusion = p.sigma * np.sqrt(dt) * rng.standard_normal(size=x.shape)
        return x + drift + diffusion

    def drift(self, x: np.ndarray) -> np.ndarray:
        """
        Deterministic part f(x) = theta (mu - x).

        Useful for Jacobian / linearization.
        """
        x = np.asarray(x, dtype=float)
        p = self.params
        return p.theta * (p.mu - x)

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        """
        Local derivative df/dx = -theta (identity).

        Returns a diagonal representation as a 1D array: each entry is -theta.
        """
        x = np.asarray(x, dtype=float)
        return -self.params.theta * np.ones_like(x)


# Optional placeholder for later CIR-style process
@dataclass(frozen=True)
class CIRParams:
    """
    Placeholder for a Cox–Ingersoll–Ross style process:

        dX_t = kappa (theta - X_t) dt + sigma sqrt(X_t) dW_t

    Not implemented yet; here so backbone signature has a place to plug in.
    """
    kappa: float
    theta: float
    sigma: float


class CIRProcess:
    """
    Stub: implement later if needed.

    For now, calling step(...) raises NotImplementedError so you don't
    silently use half-baked math in production.
    """

    def __init__(self, params: CIRParams):
        self.params = params

    def step(
        self,
        x: np.ndarray,
        dt: float,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        raise NotImplementedError("CIRProcess.step is not implemented yet.")

    def drift(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError("CIRProcess.drift is not implemented yet.")

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError("CIRProcess.jacobian is not implemented yet.")
