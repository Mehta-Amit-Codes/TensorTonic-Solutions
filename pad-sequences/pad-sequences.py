import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    n = len(seqs)
    if n == 0:
        return np.empty((0, 0), dtype=int)

    L = max(map(len, seqs)) if max_len is None else max_len

    # Pre-fill with the pad value, then copy each row's kept prefix over it.
    out = np.full((n, L), pad_value, dtype=int)
    for i, s in enumerate(seqs):
        k = len(s) if len(s) < L else L        # truncate at the end if too long
        if k:
            out[i, :k] = s[:k]
    return out