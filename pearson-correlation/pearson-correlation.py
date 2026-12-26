import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    X = np.asarray(X, dtype=float)                       # (N, D)
    N = X.shape[0]
    const = X.max(axis=0) == X.min(axis=0)               # exact zero-variance test (immune to rounding in the mean)
    Xc = X - X.mean(axis=0)                              # centre every feature
    cov = (Xc.T @ Xc) / (N - 1)                          # sample covariance, one BLAS call
    sd = np.sqrt(np.diag(cov))                           # feature standard deviations
    sd[const] = np.nan                                   # zero variance -> its row and column become NaN
    R = cov / np.outer(sd, sd)                           # R_ij = cov_ij / (sd_i * sd_j)
    np.clip(R, -1.0, 1.0, out=R)                         # remove rounding overshoot (NaN stays NaN)
    d = np.arange(R.shape[0])
    R[d, d] = np.where(const, np.nan, 1.0)               # exact 1.0 diagonal, NaN where variance is zero
    return R