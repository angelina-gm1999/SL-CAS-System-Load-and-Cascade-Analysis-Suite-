from __future__ import annotations

import numpy as np
from typing import Callable, Tuple


# -------------------------------------------------------------------
# 1) Exponential intensity: λ(s) = λ0 * exp(β · s)
# -------------------------------------------------------------------

def exponential_intensity(state, lambda0: float, beta) -> float:
    """
    Compute λ(s) = λ0 * exp(β · s).

    state : float or 1D array
        Current state / summary score.
    lambda0 : float
        Baseline intensity.
    beta : float or 1D array
        Sensitivity of intensity to state.

    Returns
    -------
    float
        Instantaneous intensity λ(s).
    """
    s = np.asarray(state, dtype=float)
    b = np.asarray(beta, dtype=float)

    if s.ndim == 0 and b.ndim == 0:
        z = b * s
    else:
        # assume 1D vectors → dot product
        z = float(np.dot(b.ravel(), s.ravel()))

    lam = float(lambda0) * float(np.exp(z))
    return lam


# -------------------------------------------------------------------
# 2) Hawkes accumulator (exponential kernel)
#
#   k_{t+1} = k_t * exp(-decay * dt) + alpha * n_events_t
#   λ_t     = λ0 + k_{t+1}
# -------------------------------------------------------------------

def hawkes_accumulator_step(
    kernel_state: float,
    n_events: int,
    alpha: float,
    decay: float,
    dt: float,
    lambda0: float,
) -> Tuple[float, float]:
    """
    One-step update of a Hawkes-style exponential kernel accumulator.

    kernel_state : float
        Previous kernel contribution (k_t).
    n_events : int
        Number of events in [t, t+dt).
    alpha : float
        Jump in intensity per event.
    decay : float
        Exponential decay rate of past influence.
    dt : float
        Time step.
    lambda0 : float
        Baseline intensity (λ0).

    Returns
    -------
    k_next : float
        Updated kernel state.
    lam_t : float
        Intensity λ_t = λ0 + k_next.
    """
    k_next = kernel_state * np.exp(-decay * dt) + alpha * n_events
    lam_t = lambda0 + k_next
    return float(k_next), float(lam_t)


# -------------------------------------------------------------------
# 3) Thinning method (Ogata-style) for inhomogeneous Poisson
# -------------------------------------------------------------------

def thinning_inhomogeneous_poisson(
    intensity_fn: Callable[[float], float],
    t0: float,
    t_end: float,
    lambda_max: float,
    rng: np.random.Generator | None = None,
):
    """
    Simulate an inhomogeneous Poisson process on [t0, t_end]
    using thinning, given an intensity function λ(t) bounded by lambda_max.

    intensity_fn : callable
        Function λ(t) returning non-negative scalar intensity.
    t0, t_end : float
        Start and end times.
    lambda_max : float
        Upper bound such that λ(t) <= lambda_max for all t in [t0, t_end].
    rng : np.random.Generator, optional
        RNG for reproducibility. If None, use default.

    Returns
    -------
    np.ndarray
        Sorted array of event times.
    """
    if rng is None:
        rng = np.random.default_rng()

    t = float(t0)
    events = []

    while t < t_end:
        # Propose next arrival with exponential waiting time
        u = rng.random()
        if u <= 0.0:
            continue
        w = -np.log(u) / lambda_max
        t = t + w

        if t >= t_end:
            break

        # Accept with probability λ(t) / λ_max
        lam_t = float(intensity_fn(t))
        if lam_t < 0:
            raise ValueError(f"Negative intensity at t={t}: {lam_t}")

        if lam_t > lambda_max * 1.000001:
            # If this happens, your lambda_max is bullshit.
            raise ValueError(
                f"intensity_fn(t)={lam_t} exceeds lambda_max={lambda_max} at t={t}"
            )

        d = rng.random()
        if d <= lam_t / lambda_max:
            events.append(t)

    return np.array(events, dtype=float)
