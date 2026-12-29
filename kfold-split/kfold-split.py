import numpy as np

def kfold_split(N: int, k: int, shuffle: bool = True, seed: int = 0) -> list:
    """
    Returns a list of dictionaries with train_idx and val_idx.
    """
    idx = np.random.default_rng(seed).permutation(N) if shuffle else np.arange(N)   # int64 either way
    base, extra = divmod(N, k)                                   # first `extra` folds get one more index
    folds = []
    start = 0
    for i in range(k):
        stop = start + base + (1 if i < extra else 0)
        folds.append({"train_idx": np.concatenate((idx[:start], idx[stop:])),      # everything outside this fold
                      "val_idx": idx[start:stop].copy()})
        start = stop
    return folds