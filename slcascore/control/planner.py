from __future__ import annotations
import numpy as np
from .mpc_linear import LinearMPC
from .scoring import intervention_score

class StabilizationPlanner:
    """
    Generate shortlist of recommended interventions.
    Uses:
        - simple linear MPC for candidate actions
        - risk-aware scoring to rank interventions
    """

    def __init__(self, A, B, Q, R, horizon: int = 5, alpha: float = 0.5):
        self.A = np.asarray(A, float)
        self.B = np.asarray(B, float)
        self.Q = np.asarray(Q, float)
        self.R = np.asarray(R, float)
        self.horizon = horizon
        self.alpha = alpha

    def propose(self, state: np.ndarray,
                risk_before: np.ndarray,
                simulate_fn) -> list:
        """
        simulate_fn(control_vector) -> predicted_risk_after (vector)

        Returns:
            List of dicts of length 1–3:
            {
                "control": u,
                "score": score,
                "risk_after": r,
            }
        """
        # Build MPC and get candidate control
        mpc = LinearMPC(self.A, self.B, self.Q, self.R, self.horizon)
        sol = mpc.solve(state)
        u0 = sol["u0"]

        # Generate variations: scaled versions of u0
        candidates = [
            0.5 * u0,
            1.0 * u0,
            1.5 * u0,
        ]

        scored = []
        for u in candidates:
            risk_after = simulate_fn(u)
            s = intervention_score(risk_before, risk_after, u, self.alpha)
            scored.append({
                "control": u,
                "score": s,
                "risk_after": risk_after,
            })

        # Sort best-first
        scored.sort(key=lambda x: x["score"], reverse=True)

        # Return top 3
        return scored[:3]
