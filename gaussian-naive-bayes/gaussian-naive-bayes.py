import math

def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    """
    Returns a predicted class label for every test sample.
    """
    EPS = 1e-9
    n = len(X_train)
    d = len(X_train[0])

    # Group rows by class in one pass: O(n)
    groups = {}
    for row, label in zip(X_train, y_train):
        groups.setdefault(label, []).append(row)

    # Per class precompute everything that does not depend on the test sample:
    #   score(x) = const_c - sum_j (x_j - mu_cj)^2 * inv_cj
    # where const_c = log P(c) - 0.5 * sum_j log(2*pi*var_cj), inv_cj = 1 / (2*var_cj)
    # Sorted labels make tie-breaking deterministic (smallest label wins).
    try:
        labels = sorted(groups)
    except TypeError:
        labels = list(groups)

    params = []  # (label, const, mu list, inv list)
    two_pi = 2.0 * math.pi
    for c in labels:
        rows = groups[c]
        nc = len(rows)

        # Mean (column sums)
        mu = [0.0] * d
        for r in rows:
            for j in range(d):
                mu[j] += r[j]
        mu = [s / nc for s in mu]

        # Population variance (divide by n_c), two-pass for numerical stability
        var = [0.0] * d
        for r in rows:
            for j in range(d):
                diff = r[j] - mu[j]
                var[j] += diff * diff
        var = [v / nc + EPS for v in var]

        const = math.log(nc / n)          # log prior
        inv = [0.0] * d
        for j in range(d):
            const -= 0.5 * math.log(two_pi * var[j])
            inv[j] = 0.5 / var[j]
        params.append((c, const, mu, inv))

    # Predict: O(m * k * d)
    rng = range(d)
    preds = []
    for x in X_test:
        best_label = None
        best_score = -math.inf
        for c, const, mu, inv in params:
            s = const
            for j in rng:
                diff = x[j] - mu[j]
                s -= diff * diff * inv[j]
            if best_label is None or s > best_score:
                best_score = s
                best_label = c
        preds.append(int(best_label))
    return preds