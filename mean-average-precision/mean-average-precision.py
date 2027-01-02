import numpy as np

def mean_average_precision(y_true_list: list, y_score_list: list, k: int | None = None) -> dict:
    """
    Returns a dictionary with map_value and ap_per_query.
    """
    aps = []
    for y, s in zip(y_true_list, y_score_list):
        y = np.asarray(y, dtype=np.float64)
        R = y.sum()                                           # total relevant items in the query (not cut by k)
        if R == 0:
            aps.append(0.0)
            continue
        order = np.argsort(-np.asarray(s, dtype=np.float64), kind="stable")   # descending score, ties keep input order
        rel = y[order]
        if k is not None:
            rel = rel[:max(k, 0)]                             # only ranks through k contribute to the numerator
        if rel.size == 0:
            aps.append(0.0)
            continue
        ranks = np.arange(1, rel.size + 1)
        aps.append(float((np.cumsum(rel) / ranks * rel).sum() / R))   # precision at each relevant rank, averaged over R
    return {"map_value": float(np.mean(aps)) if aps else 0.0, "ap_per_query": aps}