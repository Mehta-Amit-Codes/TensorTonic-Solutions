import numpy as np

def streaming_minmax(D: int, batches: list, eps: float = 1e-8) -> dict:
    """
    Returns a dictionary with normalized_batches, min, and max.
    """
    mn = np.full(D, np.inf)                              # running minimum
    mx = np.full(D, -np.inf)                             # running maximum
    out = []
    for b in batches:
        b = np.asarray(b, dtype=float)                   # (n, D)
        np.minimum(mn, b.min(axis=0), out=mn)            # update state BEFORE normalizing this batch
        np.maximum(mx, b.max(axis=0), out=mx)
        out.append((b - mn) / np.maximum(mx - mn, eps))  # one denominator per feature, broadcast over rows
    return {"normalized_batches": out, "min": mn, "max": mx}