import numpy as np

def percentiles(x: list, q: list) -> np.ndarray:
    """
    Returns a NumPy array of percentiles.
    """
    a = np.asarray(x, dtype=np.float64)
    qs = np.asarray(q, dtype=np.float64)
    if qs.size == 0:
        return np.empty(0, dtype=np.float64)
    n = a.size
    r = qs * (n - 1) / 100.0                              # zero-based fractional position (one rounding step)
    lo = np.floor(r).astype(np.int64)
    hi = np.minimum(np.ceil(r).astype(np.int64), n - 1)   # guards against r landing a hair above n-1
    lo = np.minimum(lo, hi)
    w = r - lo
    idx = np.unique(np.concatenate((lo, hi)))
    if n > 2048 and idx.size <= 16:                       # few order statistics needed: O(n) selection beats a full sort
        a = np.partition(a, idx)
    else:
        a = np.sort(a)
    xl = a[lo]
    xu = a[hi]
    return xl + w * (xu - xl)                             # linear interpolation between the neighbours