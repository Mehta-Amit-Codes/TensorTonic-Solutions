import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    a = np.asarray(y)                                # labels as an array
    n = a.size
    if n == 0:                                       # empty node
        return 0.0
    lo, hi = int(a.min()), int(a.max())
    if hi - lo < 4 * n + 1024:                       # compact label range -> O(n) bincount
        counts = np.bincount(a - lo)                 # shift so negative labels work
    else:                                            # huge sparse labels -> fall back to sort
        counts = np.unique(a, return_counts=True)[1]
    counts = counts[counts > 0]                      # drop empty classes, log2(0) never evaluated
    p = counts / n                                   # class fractions
    return float(0.0 - np.dot(p, np.log2(p)))        # -sum(p*log2 p); "0.0 -" avoids printing -0.0