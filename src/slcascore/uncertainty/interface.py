import numpy as np
from slcascore.uncertainty.delta import delta_variance
from slcascore.uncertainty.mc import mc_propagate


def propagate_uncertainty(
    f,
    x_mean: np.ndarray,
    cov: np.ndarray,
    jac: np.ndarray | None = None,
    samples: np.ndarray | None = None,
    mode: str = "auto",
    mc_samples: int = 5000,
):
    """
    Unified uncertainty propagation interface for KPIs.

    Parameters
    ----------
    f : callable
        KPI function f(x).
    x_mean : np.ndarray
        Mean metric vector (point of linearization).
    cov : np.ndarray
        Covariance matrix of metrics.
    jac : np.ndarray | None
        Jacobian df/dx evaluated at mean. Required for delta method.
    samples : np.ndarray | None
        Pre-generated Monte Carlo samples. If None and MC is needed,
        samples are drawn from N(x_mean, cov).
    mode : {"auto", "delta", "mc"}
        auto  – delta if jac is available and f is smooth, else MC.
        delta – force delta method.
        mc    – force Monte Carlo.
    mc_samples : int
        How many samples to use if MC is generated internally.

    Returns
    -------
    mean, std : tuple of floats
    """

    # Always ensure numpy arrays
    x_mean = np.asarray(x_mean)
    cov = np.asarray(cov)

    # -----------------------------------------------------
    # Determine mode
    # -----------------------------------------------------
    if mode == "delta":
        if jac is None:
            raise ValueError("Delta method requires a Jacobian.")
        var = delta_variance(jac, cov)
        std = np.sqrt(var)
        return float(f(x_mean)), float(std)

    if mode == "mc":
        if samples is None:
            samples = np.random.multivariate_normal(
                mean=x_mean,
                cov=cov,
                size=mc_samples,
            )
        mc_mean, mc_std = mc_propagate(f, samples)
        return float(mc_mean), float(mc_std)

    # -----------------------------------------------------
    # AUTO mode (recommended)
    # -----------------------------------------------------
    if mode == "auto":
        # If Jacobian is provided, trust delta method for speed.
        if jac is not None:
            var = delta_variance(jac, cov)
            std = np.sqrt(var)
            return float(f(x_mean)), float(std)

        # Otherwise fall back to MC
        if samples is None:
            samples = np.random.multivariate_normal(
                mean=x_mean,
                cov=cov,
                size=mc_samples,
            )
        mc_mean, mc_std = mc_propagate(f, samples)
        return float(mc_mean), float(mc_std)

    raise ValueError(f"Unknown mode '{mode}'")
