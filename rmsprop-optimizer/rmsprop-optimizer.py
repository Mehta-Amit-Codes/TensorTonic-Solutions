import numpy as np

def rmsprop_step(
    w: list,
    g: list,
    s: list,
    lr: float = 0.001,
    beta: float = 0.9,
    eps: float = 1e-8,
) -> tuple[list, list]:
    """
    Returns (new_w, new_s) with the same shapes as the inputs.
    """
    w = np.asarray(w, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)

    # s_t = beta * s + (1 - beta) * g^2   (fresh array; inputs are never mutated)
    s_new = beta * s
    s_new += (1.0 - beta) * (g * g)

    # w_t = w - lr * g / sqrt(s_t + eps)   (eps goes inside the square root)
    denom = s_new + eps
    np.sqrt(denom, out=denom)
    np.divide(g, denom, out=denom)       # denom now holds g / sqrt(s_t + eps)
    denom *= lr
    w_new = w - denom

    return w_new.tolist(), s_new.tolist()