import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    half = (d_model + 1) // 2                          # frequency pairs (sin columns)
    inv_freq = np.exp(-(2.0 * np.arange(half, dtype=np.float64) / d_model) * np.log(base))

    # Angle addition: pos = hi*K + lo  =>  sin/cos(pos*f) from two small tables
    # instead of 2*L*half transcendental calls (the dominant cost).
    K = max(1, int(np.sqrt(seq_len)))
    H = -(-seq_len // K)
    lo = np.arange(K, dtype=np.float64)[:, None] * inv_freq            # (K, half)
    hi = (np.arange(H, dtype=np.float64) * K)[:, None] * inv_freq      # (H, half)
    s_lo, c_lo = np.sin(lo), np.cos(lo)
    s_hi, c_hi = np.sin(hi), np.cos(hi)

    out = np.empty((H, K, half, 2), dtype=np.float64)
    tmp = np.empty((H, K, half), dtype=np.float64)
    # sin(a+b) = sin a cos b + cos a sin b
    np.multiply(s_hi[:, None, :], c_lo[None, :, :], out=out[..., 0])
    np.multiply(c_hi[:, None, :], s_lo[None, :, :], out=tmp)
    out[..., 0] += tmp
    # cos(a+b) = cos a cos b - sin a sin b
    np.multiply(c_hi[:, None, :], c_lo[None, :, :], out=out[..., 1])
    np.multiply(s_hi[:, None, :], s_lo[None, :, :], out=tmp)
    out[..., 1] -= tmp

    pe = out.reshape(H * K, 2 * half)[:seq_len, :d_model]   # interleaved sin,cos columns
    return np.ascontiguousarray(pe)