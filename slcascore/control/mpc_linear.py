from __future__ import annotations
import numpy as np

class LinearMPC:
    """
    Simple finite-horizon MPC on linearized dynamics:
        s_{t+1} = A s_t + B u_t
        cost = sᵀQs + uᵀRu

    Unconstrained LQR/MPC: solve with Riccati recursion, return u₀.
    """

    def __init__(self, A: np.ndarray, B: np.ndarray,
                 Q: np.ndarray, R: np.ndarray, horizon: int):
        self.A = np.asarray(A, float)
        self.B = np.asarray(B, float)
        self.Q = np.asarray(Q, float)
        self.R = np.asarray(R, float)
        self.H = int(horizon)

    def solve(self, state0: np.ndarray) -> dict:
        """
        Returns:
            {
                "u0": optimal first control step,
                "K": feedback gains per step,
                "P": cost-to-go matrices,
            }
        """
        A, B, Q, R = self.A, self.B, self.Q, self.R
        n = A.shape[0]
        m = B.shape[1]

        P = [None] * (self.H + 1)
        K = [None] * self.H

        # Terminal cost
        P[self.H] = Q.copy()

        # Backward Riccati recursion
        for t in reversed(range(self.H)):
            Pt1 = P[t+1]
            S = R + B.T @ Pt1 @ B
            Kt = np.linalg.solve(S, B.T @ Pt1 @ A)
            P[t] = Q + A.T @ Pt1 @ (A - B @ Kt)
            K[t] = Kt

        # Forward: compute u0
        s0 = np.asarray(state0, float)
        u0 = -K[0] @ s0

        return {"u0": u0, "K": K, "P": P}
