import numpy as np

def stratified_split(X: list, y: list, test_size: float = 0.2, seed: int = 42) -> dict:
    """
    Returns a dictionary with X_train, X_test, y_train, and y_test.
    """
    X = np.asarray(X)                                   # features as an array
    y = np.asarray(y)                                   # labels as an array
    rng = np.random.default_rng(seed)                   # ONE generator reused for every class

    classes, inv = np.unique(y, return_inverse=True)    # sorted labels + class id per sample
    order = np.argsort(inv, kind="stable")              # indices grouped by class, original order inside
    counts = np.bincount(inv)                           # samples per class
    bounds = np.concatenate(([0], np.cumsum(counts)))   # start/end of each class block in `order`

    test_mask = np.zeros(len(y), dtype=bool)            # True = goes to test

    for c in range(len(classes)):                       # ascending label order
        idx = order[bounds[c]:bounds[c + 1]]            # indices of this class
        n_c = idx.size                                  # class size
        n_test = int(np.round(n_c * test_size))         # round(n_c * t)
        if n_c > 1:                                     # keep at least one sample for training
            n_test = min(n_test, n_c - 1)
        test_mask[rng.permutation(idx)[:n_test]] = True # first n_test shuffled indices -> test

    return {
        "X_train": X[~test_mask],                       # boolean mask keeps original index order (sorted)
        "X_test": X[test_mask],
        "y_train": y[~test_mask],
        "y_test": y[test_mask],
    }