import numpy as np

def initialize_mcts_edges(policy_logits: np.ndarray, legal_mask: np.ndarray) -> dict:
    """
    Returns: N as an int64 array; W, Q, and P as float64 arrays in a dictionary.
    """
    logits = np.asarray(policy_logits, dtype=np.float64)       # no copy if already float64; never written to
    mask = np.asarray(legal_mask, dtype=bool)
    n = logits.shape[0]
    legal = logits[mask]                                       # only legal logits (fancy indexing makes a new array)
    e = np.exp(legal - legal.max())                            # subtract the largest LEGAL logit: overflow-safe
    P = np.zeros(n, dtype=np.float64)                          # illegal actions stay exactly 0
    P[mask] = e / e.sum()                                      # softmax over the legal set only
    return {"N": np.zeros(n, dtype=np.int64),                  # visit counts
            "W": np.zeros(n, dtype=np.float64),                # total values
            "Q": np.zeros(n, dtype=np.float64),                # mean values
            "P": P}                                            # priors