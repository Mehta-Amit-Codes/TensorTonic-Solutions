
import numpy as np

def sigmoid(x):
    x = np.asarray(x, dtype=float)
    result = 1.0 / (1.0 + np.exp(-x))

    if result.ndim == 0:
        return float(result)

    return result
