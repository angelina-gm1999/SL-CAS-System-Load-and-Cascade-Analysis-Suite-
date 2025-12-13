from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple


@dataclass
class WeightRegressionResult:
    """Returned by calibrate_edge_weights()"""
    weights: Dict[Tuple[str, str], float]
    diagnostics: Dict[str, Any]


def _lagged_matrix(x: np.ndarray, lag: int) -> np.ndarray:
    """
    Return X_{t-lag} aligned to Y_t.

    x: shape (T, n)
    lag: int >= 0
    """
    if lag < 0:
        raise ValueError("Lag must be >= 0")

    if lag == 0:
        return x[:-1]

    if lag >= len(x):
        raise ValueError("Lag too large for available samples.")

    return x[:-lag-1]


def calibrate_edge_weights(
    states: np.ndarray,
    edge_specs: List[Dict[str, Any]],
    ridge: float = 1e-3,
) -> WeightRegressionResult:
    """
    Estimate edge weights W_ij from state transitions.

    states:
        Array (T, N) with T time steps and N state dimensions.
        These must already be transformed model-space values.

    edge_specs:
        List of edge dicts containing:
            'from_index': int
            'to_index': int
            'lag': int
            (weight is what we estimate)

    ridge:
        L2 regularization penalty.

    Returns
    -------
    WeightRegressionResult with:
        weights[(i,j)] = estimated_weight
        diagnostics: { 'r2': ..., 'n_edges': ..., 'n_samples': ... }
    """
    T, N = states.shape
    if T < 5:
        raise ValueError("Not enough samples for regression calibration.")

    # Build design matrix and targets
    X_blocks = []
    y_blocks = []
    edge_keys = []

    # Y_t is always s_{t+1}
    y_all = states[1:]

    for e in edge_specs:
        i = e["from_index"]
        j = e["to_index"]
        lag = int(e.get("lag", 0))

        # X_block = state of i at t-lag
        # aligned with y = next state of j
        if lag == 0:
            X_block = states[:-1, i]
            y_block = y_all[:, j]
        else:
            if lag >= (T - 1):
                continue
            X_block = states[:-lag-1, i]
            y_block = states[lag+1:, j]

        X_blocks.append(X_block.reshape(-1, 1))
        y_blocks.append(y_block.reshape(-1, 1))
        edge_keys.append((i, j))

    if not X_blocks:
        return WeightRegressionResult(weights={}, diagnostics={"r2": 0.0})

    # Stack for regression
    X = np.hstack(X_blocks)
    y = np.mean(np.hstack(y_blocks), axis=1)  # target = avg influence on node j

    # Ridge regression closed form: w = (X^T X + λI)^(-1) X^T y
    XtX = X.T @ X
    reg = ridge * np.eye(XtX.shape[0])
    w = np.linalg.solve(XtX + reg, X.T @ y)

    # Compute simple diagnostics
    y_pred = X @ w
    ss_res = float(np.sum((y - y_pred)**2))
    ss_tot = float(np.sum((y - np.mean(y))**2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    # Pack weights
    weight_map = {edge_keys[k]: float(w[k]) for k in range(len(edge_keys))}

    return WeightRegressionResult(
        weights=weight_map,
        diagnostics={
            "r2": r2,
            "n_edges": len(edge_keys),
            "n_samples": len(y),
        },
    )
