import numpy as np

def roc_curve(y_true: list, y_score: list) -> dict:
    """
    Returns a dictionary with fpr, tpr, and thresholds.
    """
    y = np.asarray(y_true) == 1
    s = np.asarray(y_score, dtype=np.float64)

    order = np.argsort(s)[::-1]                    # descending score; tie order is irrelevant
    s = s[order]
    y = y[order]

    tp = np.cumsum(y, dtype=np.int64)              # positives admitted after each sample
    fp = np.arange(1, y.size + 1, dtype=np.int64) - tp   # the rest are negatives

    # Last index of every run of equal scores = one threshold per unique score.
    last = np.flatnonzero(np.concatenate((s[1:] != s[:-1], [True])))

    P = tp[-1]
    N = y.size - P
    fpr = np.empty(last.size + 1)
    tpr = np.empty(last.size + 1)
    thr = np.empty(last.size + 1)
    fpr[0] = tpr[0] = 0.0
    thr[0] = np.inf
    fpr[1:] = fp[last] / N
    tpr[1:] = tp[last] / P
    thr[1:] = s[last]
    return {"fpr": fpr, "tpr": tpr, "thresholds": thr}