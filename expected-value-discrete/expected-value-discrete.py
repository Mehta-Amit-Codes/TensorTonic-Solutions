import numpy as np

def expected_value_discrete(x: list, p: list) -> float:
    """
    Returns the expected value as a Python float.
    """
    return float(np.dot(np.asarray(x, dtype=float), np.asarray(p, dtype=float)))