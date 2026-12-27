import numpy as np

def leaky_relu(x: list | float, alpha: float = 0.01) -> np.ndarray:
    """
    Returns elementwise Leaky ReLU values as a NumPy array matching the input shape.
    """
    a = np.asarray(x)                                       # scalar -> 0-d, list -> array
    if a.dtype.kind != 'f':                                 # ints/bools -> float64, like the expected outputs
        a = a.astype(np.float64)
    return np.where(a >= 0, a, a * alpha)                   # x for x >= 0, alpha*x otherwise (correct for any alpha >= 0)