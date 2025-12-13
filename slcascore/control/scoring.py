from __future__ import annotations
import numpy as np

def risk_reduction_score(risk_before: np.ndarray,
                         risk_after: np.ndarray) -> float:
    """
    Score > 0 means improvement.
    """
    risk_before = np.asarray(risk_before, float)
    risk_after = np.asarray(risk_after, float)

    delta = risk_before - risk_after
    return float(delta.sum())

def action_effort_penalty(control: np.ndarray, alpha: float = 1.0) -> float:
    """
    Penalize large adjustments.
    """
    u = np.asarray(control, float)
    return alpha * float(np.linalg.norm(u, ord=1))

def intervention_score(risk_before: np.ndarray,
                       risk_after: np.ndarray,
                       control: np.ndarray,
                       alpha: float = 1.0) -> float:
    """
    Higher = better. (risk_reduction - penalty)
    """
    return risk_reduction_score(risk_before, risk_after) - action_effort_penalty(control, alpha)
