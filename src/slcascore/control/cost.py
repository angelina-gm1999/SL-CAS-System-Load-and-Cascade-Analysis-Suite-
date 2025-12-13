from __future__ import annotations
import numpy as np

def quadratic_state_cost(state: np.ndarray, Q: np.ndarray) -> float:
    """
    L(s) = sᵀ Q s
    """
    s = np.asarray(state, float)
    return float(s.T @ Q @ s)

def quadratic_control_cost(control: np.ndarray, R: np.ndarray) -> float:
    """
    L(u) = uᵀ R u
    """
    u = np.asarray(control, float)
    return float(u.T @ R @ u)

def combined_cost(state: np.ndarray, control: np.ndarray,
                  Q: np.ndarray, R: np.ndarray) -> float:
    """
    Full stage cost: sᵀQs + uᵀRu
    """
    return quadratic_state_cost(state, Q) + quadratic_control_cost(control, R)
