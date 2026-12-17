import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    a = np.asarray(A)
    n, m = a.shape
    out = np.empty((m, n), dtype=a.dtype)   # fresh output, never a view of the input
    # Row j of the result is column j of the input: out[j, i] = a[i, j].
    # One strided copy per column: m iterations, each a vectorised C-level copy.
    for j in range(m):
        out[j] = a[:, j]
    return out