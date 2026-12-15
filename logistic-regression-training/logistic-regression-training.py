import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    e = np.exp(-np.abs(z))                      # never overflows
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    n, d = X.shape

    w = np.zeros(d)
    b = 0.0
    XT = X.T                  # transpose once, outside the loop
    scale = lr / n            # fold lr and 1/N into one constant

    for _ in range(steps):
        err = _sigmoid(X @ w + b) - y     # p - y, shape (N,)
        w -= scale * (XT @ err)           # dL/dw = X^T (p - y) / N
        b -= scale * err.sum()            # dL/db = mean(p - y)

    return w, float(b)