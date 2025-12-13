from __future__ import annotations

import numpy as np
from typing import Dict, Any, List


def _exp_intensity(s: float, base: float, params: Dict[str, Any]) -> float:
    """
    λ(s) = base * exp(beta * s)
    """
    beta = float(params.get("beta", 0.0))
    lam = base * np.exp(beta * s)
    return float(lam)


def _logistic_intensity(s: float, base: float, params: Dict[str, Any]) -> float:
    """
    λ(s) = base * σ(beta * s + bias)
    """
    beta = float(params.get("beta", 1.0))
    bias = float(params.get("bias", 0.0))
    x = beta * s + bias
    sig = 1.0 / (1.0 + np.exp(-x))
    lam = base * sig
    return float(lam)


def _linear_intensity(s: float, base: float, params: Dict[str, Any]) -> float:
    """
    λ(s) = max(0, base + alpha * s)
    """
    alpha = float(params.get("alpha", 0.0))
    lam = base + alpha * s
    return float(max(0.0, lam))


def _piecewise_mult_intensity(s: float, base: float, params: Dict[str, Any]) -> float:
    """
    Piecewise multiplier on base.

    params:
      breaks: [b1, b2, ...] (sorted)
      values: [v0, v1, ..., v_n] with len(values) == len(breaks) + 1

    Logic:
      if s <= breaks[0]: factor = v0
      elif s <= breaks[1]: factor = v1
      ...
      else: factor = v_n
    """
    breaks = params.get("breaks", [])
    values = params.get("values", [])

    if not isinstance(breaks, (list, tuple)) or not isinstance(values, (list, tuple)):
        raise ValueError("piecewise intensity requires 'breaks' and 'values' lists")

    if len(values) != len(breaks) + 1:
        raise ValueError("len(values) must be len(breaks) + 1")

    # fall through piecewise
    for idx, b in enumerate(breaks):
        if s <= float(b):
            factor = float(values[idx])
            break
    else:
        factor = float(values[-1])

    lam = base * factor
    return float(max(0.0, lam))


_INTENSITY_DISPATCH = {
    "exp": _exp_intensity,
    "logistic": _logistic_intensity,
    "linear": _linear_intensity,
    "piecewise": _piecewise_mult_intensity,
}


def compute_state_intensity(
    s: float,
    base_rate: float,
    spec: Dict[str, Any] | None,
) -> float:
    """
    Compute state-dependent jump intensity for a single node.

    Parameters
    ----------
    s : float
        Node state (typically one KPI-transformed coordinate).

    base_rate : float
        Baseline jump rate ν0.

    spec : dict or None
        {
          "type": "exp" | "logistic" | "linear" | "piecewise",
          "params": {...}
        }

        If None, returns base_rate.

    Returns
    -------
    float
        Non-negative intensity λ(s), optionally capped by max_rate.
    """
    if base_rate < 0:
        raise ValueError("base_rate must be non-negative")

    if spec is None:
        lam = base_rate
    else:
        itype = spec.get("type", "exp")
        params = spec.get("params", {}) or {}
        fn = _INTENSITY_DISPATCH.get(itype)
        if fn is None:
            raise ValueError(f"Unknown intensity type: {itype}")
        lam = fn(float(s), float(base_rate), params)

    # optional cap
    max_rate = None
    if spec is not None:
        max_rate = spec.get("max_rate", None)

    lam = float(lam)
    if lam < 0:
        lam = 0.0

    if max_rate is not None:
        lam = min(lam, float(max_rate))

    return lam


def compute_state_intensities(
    state: np.ndarray,
    node_specs: List[Dict[str, Any]],
    state_index_key: str = "state_index",
) -> np.ndarray:
    """
    Compute per-node state-dependent intensities.

    node_specs[i] may contain:
      - "base_jump_rate": float
      - "jump_intensity": { "type": ..., "params": {...}, "max_rate": ... }
      - state_index_key: which coordinate of `state` to read for that node

    If base_jump_rate is missing, default = 0.0.
    If jump_intensity is missing, intensity = base_jump_rate.

    Parameters
    ----------
    state : np.ndarray, shape (n_state,)
        Current state vector in canonical coords.

    node_specs : list of dict
        Node configs.

    state_index_key : str
        Key in node_spec pointing to state index (default "state_index").

    Returns
    -------
    np.ndarray, shape (len(node_specs),)
        Intensity per node.
    """
    n = len(node_specs)
    lam = np.zeros(n, dtype=float)

    for i, spec in enumerate(node_specs):
        base = float(spec.get("base_jump_rate", 0.0))

        idx = spec.get(state_index_key, i)
        if idx < 0 or idx >= state.shape[0]:
            raise IndexError(f"state_index {idx} out of bounds for state dim {state.shape[0]}")

        s_val = float(state[idx])
        j_spec = spec.get("jump_intensity", None)

        lam[i] = compute_state_intensity(s_val, base, j_spec)

    return lam
