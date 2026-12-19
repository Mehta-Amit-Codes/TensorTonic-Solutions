import numpy as np

def adam_step(
    param: list,
    grad: list,
    m: list,
    v: list,
    t: int,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (param_new, m_new, v_new) as NumPy arrays.
    """
    p = np.asarray(param, dtype=np.float64)
    g = np.asarray(grad, dtype=np.float64)

    # Raw moments (fresh arrays; the caller's lists are never touched)
    m_new = beta1 * np.asarray(m, dtype=np.float64)
    m_new += (1.0 - beta1) * g
    v_new = beta2 * np.asarray(v, dtype=np.float64)
    v_new += (1.0 - beta2) * (g * g)

    # Bias-correction factors are scalars: fold them into scalar constants
    # instead of building m_hat / v_hat arrays.
    bc1 = 1.0 - beta1 ** t
    bc2 = 1.0 - beta2 ** t
    step = lr / bc1                       # lr * m_hat = (lr / bc1) * m_new

    denom = np.sqrt(v_new)                # sqrt(v_hat) = sqrt(v_new) / sqrt(bc2)
    denom *= 1.0 / np.sqrt(bc2)
    denom += eps

    param_new = p - step * m_new / denom
    return param_new, m_new, v_new