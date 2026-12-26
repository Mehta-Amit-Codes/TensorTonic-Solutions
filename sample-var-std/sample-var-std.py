import numpy as np
import math

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    a = np.asarray(x, dtype=np.float64)
    n = a.size
    if a.min() == a.max():                                     # constant sample: variance is exactly 0
        return {"variance": 0.0, "standard_deviation": 0.0}
    d = a - a.mean()                                           # centre every observation
    var = (np.dot(d, d) - d.sum() ** 2 / n) / (n - 1)          # corrected two-pass, Bessel's n-1
    var = max(float(var), 0.0)                                 # rounding can never push it below zero
    return {"variance": var, "standard_deviation": math.sqrt(var)}