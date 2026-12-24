import numpy as np

def bootstrap_mean(x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    """
    Returns a dictionary with bootstrap_mean, lower, and upper.
    """
    arr = np.asarray(x, dtype=float)
    n = arr.size

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))   # all resample indices at once
    means = arr[idx].mean(axis=1)                      # B bootstrap means

    alpha = (1.0 - ci) / 2.0
    lower, upper = np.quantile(means, [alpha, 1.0 - alpha])

    return {
        "bootstrap_mean": float(means.mean()),
        "lower": float(lower),
        "upper": float(upper),
    }