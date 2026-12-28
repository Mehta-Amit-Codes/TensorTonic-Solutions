import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    a = np.asarray(X, dtype=np.float64)
    c = a - a.mean(axis=axis, keepdims=True)                         # centred values
    std = np.sqrt((c * c).mean(axis=axis, keepdims=True))            # population std, reuses the centred array
    flat = (a.max(axis=axis, keepdims=True) == a.min(axis=axis, keepdims=True))   # exactly constant slice
    denom = np.where(flat | (std <= eps), np.inf, std)               # constant / tiny-std slices divide by inf -> 0
    c /= denom
    c += 0.0                                                         # turns any -0.0 into 0.0
    return c