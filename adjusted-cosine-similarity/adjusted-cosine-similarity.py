import math
import numpy as np

def adjusted_cosine_similarity(ratings_matrix: list, item_i: int, item_j: int) -> float:
    """
    Returns the adjusted cosine similarity between the requested items.
    """
    R = np.asarray(ratings_matrix, dtype=np.float64)
    a = R[:, item_i]
    b = R[:, item_j]
    both = (a != 0) & (b != 0)                                   # users who rated both items
    if not both.any():
        return 0.0
    sub = R[both]
    means = sub.sum(axis=1) / (sub != 0).sum(axis=1)             # user mean over ALL of the user's nonzero ratings
    ca = a[both] - means
    cb = b[both] - means
    sa = float(ca @ ca)
    sb = float(cb @ cb)
    if sa == 0.0 or sb == 0.0:                                   # zero denominator
        return 0.0
    sim = float(ca @ cb) / math.sqrt(sa * sb)                    # one sqrt of the product: exact when the answer is +-1
    return float(min(1.0, max(-1.0, sim)))                       # clip rounding overshoot