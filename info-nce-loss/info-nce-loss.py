import numpy as np

def info_nce_loss(Z1: list, Z2: list, temperature: float = 0.1) -> float:
    """
    Returns the loss as a float.
    """
    z1 = np.asarray(Z1, dtype=np.float64)
    z2 = np.asarray(Z2, dtype=np.float64)

    # All pairwise logits in one matmul: S[i, j] = <z1_i, z2_j> / tau
    S = (z1 @ z2.T) / temperature

    # Positive logits S[i, i] without indexing the full matrix
    pos = np.einsum("ij,ij->i", z1, z2) / temperature

    # Stable log-sum-exp per row: subtract the row max before exponentiating
    m = S.max(axis=1)
    lse = m + np.log(np.exp(S - m[:, None]).sum(axis=1))

    # -log softmax_ii = lse_i - S_ii ; mean over rows
    return float(np.mean(lse - pos))