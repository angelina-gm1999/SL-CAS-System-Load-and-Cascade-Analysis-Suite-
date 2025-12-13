import numpy as np

def mc_propagate(f, samples: np.ndarray, return_all: bool = False):
    """
    Monte Carlo uncertainty propagation for nonlinear KPIs.

    f: callable taking a single sample x -> scalar KPI
    samples: array of shape (N, d) or (N,) – N samples of metric vector
    return_all: if True, return full sample output instead of stats

    Returns:
        mean, std   (unless return_all=True)
    """
    samples = np.asarray(samples)

    vals = np.array([f(s) for s in samples])

    if return_all:
        return vals

    return vals.mean(), vals.std()
