from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class NoiseCalibrationResult:
    R: np.ndarray        # calibrated measurement noise matrix
    base_var: float
    rel_var: float
    per_kpi_var: Dict[str, float]


def calibrate_noise(
    observations: List[np.ndarray],
    predictions: List[np.ndarray],
    kpi_ids: List[str],
    min_var: float = 1e-6,
) -> NoiseCalibrationResult:
    """
    Very simple noise calibration:
        For each KPI:
            var_i = Var(y_obs_i - y_pred_i)

    This is consistent with the observation model:
        noise = diagonal variance per KPI.

    Parameters
    ----------
    observations : list[np.ndarray]
        y_obs_t arrays (m-dim each)
    predictions : list[np.ndarray]
        y_pred_t arrays (m-dim each)
    kpi_ids : list[str]
        identifiers for KPIs (must match order of obs/pred)
    min_var : float
        lower bound to avoid degenerate noise

    Returns
    -------
    NoiseCalibrationResult
    """

    if len(observations) != len(predictions):
        raise ValueError("observations and predictions must have equal length")

    if len(observations) == 0:
        raise ValueError("need data to calibrate noise")

    observations = [np.asarray(v, float) for v in observations]
    predictions  = [np.asarray(v, float) for v in predictions]

    m = observations[0].shape[0]
    if len(kpi_ids) != m:
        raise ValueError("kpi_ids length must match KPI dimension")

    # Stack residuals
    residuals = np.vstack([obs - pred for obs, pred in zip(observations, predictions)])

    # Variance per KPI
    var_vec = np.var(residuals, axis=0)
    var_vec = np.maximum(var_vec, min_var)

    # Noise matrix R
    R = np.diag(var_vec)

    # For EKF compatibility: base/relative noise equivalents
    base_var = float(np.mean(var_vec))
    rel_var  = float(np.std(var_vec) / base_var) if base_var > 0 else 0.0

    per_kpi_var = {kpi_ids[i]: float(var_vec[i]) for i in range(m)}

    return NoiseCalibrationResult(
        R=R,
        base_var=base_var,
        rel_var=rel_var,
        per_kpi_var=per_kpi_var,
    )
