from __future__ import annotations

import numpy as np
from typing import Dict, Any, List


def compute_base_jacobian(
    A: np.ndarray,
    M_l: Dict[int, np.ndarray],
    n_state: int,
    max_lag: int,
) -> np.ndarray:
    """
    Build the block Jacobian for the augmented state, ignoring all
    state-dependent modifiers.

    Augmented state = [s_t, s_{t-1}, ..., s_{t-L}]
    Dimension = (max_lag + 1) * n_state
    """

    dim = (max_lag + 1) * n_state
    J = np.zeros((dim, dim))

    # Top block row: ∂F/∂s_t
    J[0:n_state, 0:n_state] = A

    # Lag contributions: ∂F/∂s_{t-l}
    for ell, M in M_l.items():
        col = ell * n_state
        J[0:n_state, col:col+n_state] = M

    # Lower shift blocks: identity shift for augmented state
    for ell in range(1, max_lag + 1):
        row = ell * n_state
        col = (ell - 1) * n_state
        J[row:row+n_state, col:col+n_state] = np.eye(n_state)

    return J


def apply_spread_derivatives(
    J: np.ndarray,
    A: np.ndarray,
    M_l: Dict[int, np.ndarray],
    edges: List[Dict[str, Any]],
    state: np.ndarray,
    n_state: int,
    max_lag: int,
) -> None:
    """
    Add the missing derivative pieces from spread acceleration.

    Spread rule:
        A_eff[j,i] = A_base[j,i] * (1 + mu * s_i)

    F_j includes:
        F_j += A_eff[j,i] * s_i

    Full derivative:
        dF_j/ds_i = A_eff[j,i] + mu * A_base[j,i] * s_i

    We reconstruct A_base from:
        A_eff / (1 + mu * s_i)
    """

    for e in edges:
        i = e["from_index"]
        j = e["to_index"]
        lag = int(e["lag"])

        mu = float(e.get("spread_acceleration", 0.0))
        if mu == 0.0:
            continue

        if lag != 0:
            # v1: spread derivative only applied to instantaneous edges
            continue

        s_i = float(state[i])

        A_eff = A[j, i]
        factor = 1.0 + mu * s_i
        A_base = A_eff / factor if factor != 0.0 else 0.0

        extra = mu * A_base * s_i      # second derivative term

        # base Jacobian already has A_eff (from compute_base_jacobian)
        J[j, i] += extra


def compute_full_jacobian(
    A: np.ndarray,
    M_l: Dict[int, np.ndarray],
    edges: List[Dict[str, Any]],
    state: np.ndarray,
    n_state: int,
    max_lag: int,
) -> np.ndarray:
    """
    Full Jacobian, including:
      - base structural blocks
      - all static multipliers (already applied to A, M_l externally)
      - spread acceleration derivative terms
      - lag blocks for augmented state
    """

    J = compute_base_jacobian(A, M_l, n_state, max_lag)

    apply_spread_derivatives(
        J, A, M_l, edges, state, n_state, max_lag
    )

    return J
