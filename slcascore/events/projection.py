from __future__ import annotations

import numpy as np
from typing import Dict, Any, List


def project_scalar_to_domain(
    x: float,
    domain_spec: Dict[str, Any] | None,
) -> float:
    """
    Project a scalar into a valid domain according to domain_spec.

    domain_spec may contain:
      - "support": one of
            "real"          : no constraint
            "positive"      : x >= epsilon
            "unit_interval" : 0 <= x <= 1
            "bounded"       : min_value <= x <= max_value
      - "epsilon": float, for positive support (default 1e-8)
      - "min_value": float, for bounded support
      - "max_value": float, for bounded support

    If domain_spec is None, no projection is applied.
    """
    if domain_spec is None:
        return float(x)

    support = domain_spec.get("support", "real")
    eps = float(domain_spec.get("epsilon", 1e-8))

    if support == "real":
        return float(x)

    if support == "positive":
        return float(max(x, eps))

    if support == "unit_interval":
        return float(min(max(x, 0.0), 1.0))

    if support == "bounded":
        min_val = domain_spec.get("min_value", None)
        max_val = domain_spec.get("max_value", None)

        if min_val is not None:
            x = max(x, float(min_val))
        if max_val is not None:
            x = min(x, float(max_val))
        return float(x)

    # Unknown support: fail loudly
    raise ValueError(f"Unknown support type: {support}")


def apply_jump_projection(
    state: np.ndarray,
    jumps: np.ndarray,
    domain_specs: List[Dict[str, Any] | None],
) -> np.ndarray:
    """
    Apply jump increments to state and project back into valid domain.

    Parameters
    ----------
    state : np.ndarray, shape (n_state,)
        Current canonical state.

    jumps : np.ndarray, shape (n_state,)
        Jump increments to be added to state.

    domain_specs : list of dict or None, length n_state
        Per-coordinate domain specifications. See project_scalar_to_domain.

    Returns
    -------
    np.ndarray
        New state after jump + projection (does not modify inputs).
    """
    if state.shape != jumps.shape:
        raise ValueError("state and jumps must have the same shape")

    n = state.shape[0]
    if len(domain_specs) != n:
        raise ValueError("domain_specs length must match state dimension")

    new_state = np.empty_like(state, dtype=float)

    for i in range(n):
        raw_val = float(state[i] + jumps[i])
        spec = domain_specs[i]
        new_state[i] = project_scalar_to_domain(raw_val, spec)

    return new_state


def enforce_support_bounds(x: np.ndarray) -> np.ndarray:
    """
    Clip all values to the unit interval [0, 1].

    This is used as a simple global fallback to ensure stability of the state vector,
    especially after stochastic updates or numerical drift.

    Parameters
    ----------
    x : np.ndarray
        State vector to be bounded.

    Returns
    -------
    np.ndarray
        Clipped state vector with values ∈ [0.0, 1.0].
    """
    return np.clip(x, 0.0, 1.0)
