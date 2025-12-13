from __future__ import annotations

import numpy as np
from typing import List, Optional


def build_companion_A(
    A: np.ndarray,
    lag_ops: Optional[List[np.ndarray]] = None,
) -> np.ndarray:
    """
    Build the augmented (companion-form) state transition matrix A_aug.

    Base model:
        s_{t+1} = A s_t + sum_l B_l s_{t-l}

    Augmented state:
        x_t = [s_t, s_{t-1}, ..., s_{t-L}]  in R^{n(L+1)}

    Then:
        x_{t+1} = A_aug x_t

    Parameters
    ----------
    A : (n, n) array
        Operator on the current state s_t.
    lag_ops : list of (n, n) arrays, optional
        List [B_1, B_2, ..., B_L] of lag operators.
        If None or empty, we assume no explicit lag feedback.

    Returns
    -------
    A_aug : (n(L+1), n(L+1)) array
        Companion-form transition matrix.
    """
    A = np.asarray(A)
    n = A.shape[0]

    if A.shape[0] != A.shape[1]:
        raise ValueError("A must be square (n x n).")

    lag_ops = lag_ops or []
    L = len(lag_ops)

    dim = n * (L + 1)
    A_aug = np.zeros((dim, dim), dtype=float)

    # Top block row: [A, B_1, B_2, ..., B_L]
    A_aug[0:n, 0:n] = A

    for l, B in enumerate(lag_ops):
        B = np.asarray(B)
        if B.shape != (n, n):
            raise ValueError(f"lag_ops[{l}] must have shape {(n, n)}, got {B.shape}.")
        col_start = (l + 1) * n
        col_end = (l + 2) * n
        A_aug[0:n, col_start:col_end] = B

    # Subdiagonal identity blocks to shift lags:
    # s_t     <- s_t
    # s_{t-1} <- s_t
    # s_{t-2} <- s_{t-1}
    # ...
    for l in range(L):
        row_start = (l + 1) * n
        row_end = (l + 2) * n
        col_start = l * n
        col_end = (l + 1) * n
        A_aug[row_start:row_end, col_start:col_end] = np.eye(n)

    return A_aug


def build_companion_M(
    M: np.ndarray,
    n: int,
    L: int,
) -> np.ndarray:
    """
    Build the augmented noise / innovation operator M_aug.

    Base model:
        s_{t+1} = ... + M ε_t

    In augmented space:
        x_{t+1} = A_aug x_t + M_aug ε_t

    Only the *current* state block gets directly shocked; lagged
    slices just shift down.

    Parameters
    ----------
    M : (n, q) array
        Noise / innovation operator on s_t.
    n : int
        Dimension of the current state block.
    L : int
        Number of lag blocks in the augmented state.

    Returns
    -------
    M_aug : (n(L+1), q) array
    """
    M = np.asarray(M)
    if M.shape[0] != n:
        raise ValueError(
            f"M has incompatible shape {M.shape}; "
            f"expected first dimension {n}."
        )

    q = M.shape[1]
    dim = n * (L + 1)

    M_aug = np.zeros((dim, q), dtype=float)
    M_aug[0:n, :] = M

    return M_aug
