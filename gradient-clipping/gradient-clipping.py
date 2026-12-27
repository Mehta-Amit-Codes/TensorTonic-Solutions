import numpy as np

def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as g.
    """
    a = np.asarray(g, dtype=np.float64)                     # float view/copy, never modified
    flat = a.ravel()
    with np.errstate(over='ignore'):                        # huge input may overflow the squares: handled below
        norm = np.linalg.norm(flat)                         # global L2 norm over every element (BLAS)
    if not np.isfinite(norm):                               # squares overflowed: rescale by the max first
        s = np.abs(flat).max()
        norm = s * np.linalg.norm(flat / s)
    if norm <= max_norm:                                    # inside the ball: unchanged
        return a.copy()
    return a * (max_norm / norm)                            # one scalar, one pass