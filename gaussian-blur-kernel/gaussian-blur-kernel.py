import math

def gaussian_kernel(size: int, sigma: float) -> list:
    """
    Returns a square two-dimensional list.
    """
    k = size // 2
    inv = 1.0 / (2.0 * sigma * sigma)
    # G(x, y) = g(x) * g(y): only k + 1 exponentials are needed (symmetry + separability).
    half = [math.exp(-(d * d) * inv) for d in range(k + 1)]
    g = half[:0:-1] + half                      # offsets -k .. k
    s = sum(g)
    g = [v / s for v in g]                      # normalising each factor normalises the product
    return [[a * b for b in g] for a in g]