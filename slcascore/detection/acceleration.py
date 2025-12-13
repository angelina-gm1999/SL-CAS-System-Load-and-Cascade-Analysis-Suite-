from __future__ import annotations

import numpy as np


def discrete_velocity(series: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """
    First-order finite difference velocity:

        v_t = (x_{t+1} - x_t) / dt

    Parameters
    ----------
    series : (T, n) array
        Time series of state or KPI values.
    dt : float
        Time step between observations.

    Returns
    -------
    v : (T-1, n) array
    """
    series = np.asarray(series, dtype=float)
    if series.ndim != 2:
        raise ValueError("series must be 2D (T, n).")

    if dt <= 0:
        raise ValueError("dt must be positive.")

    return (series[1:] - series[:-1]) / dt


def discrete_acceleration(series: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """
    Second-order finite difference acceleration:

        a_t = (v_{t+1} - v_t) / dt

    where v_t is the discrete velocity.

    Parameters
    ----------
    series : (T, n) array
    dt : float

    Returns
    -------
    a : (T-2, n) array
    """
    v = discrete_velocity(series, dt=dt)
    return discrete_velocity(v, dt=dt)


def acceleration_magnitude(accel: np.ndarray) -> np.ndarray:
    """
    L2 magnitude of acceleration per time step:

        ||a_t||_2

    Parameters
    ----------
    accel : (K, n) array

    Returns
    -------
    mag : (K,) array
    """
    accel = np.asarray(accel, dtype=float)
    if accel.ndim != 2:
        raise ValueError("accel must be 2D (K, n).")

    return np.linalg.norm(accel, axis=1)
