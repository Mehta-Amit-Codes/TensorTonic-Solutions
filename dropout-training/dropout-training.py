import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    x = np.asarray(x, dtype=np.float64)              # no copy if already float64; input never mutated
    keep = 1.0 - p
    r = rng.random(x.shape) if rng is not None else np.random.random(x.shape)

    mask = (r < keep).astype(np.float64)             # 1 = keep, 0 = drop (P(keep) = 1 - p)
    mask *= 1.0 / keep                               # scaled mask, in place
    return x * mask, mask