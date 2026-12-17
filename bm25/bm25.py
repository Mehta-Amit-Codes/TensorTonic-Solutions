import math
from collections import Counter
import numpy as np

def bm25_score(query_tokens: list[str], docs: list[list[str]], k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    """
    Returns a NumPy array with one score per document.
    """
    n = len(docs)
    scores = np.zeros(n, dtype=np.float64)
    terms = list(dict.fromkeys(query_tokens))      # unique query terms, order kept
    if n == 0 or not terms:
        return scores

    qset = set(terms)
    lengths = np.fromiter((len(d) for d in docs), dtype=np.float64, count=n)
    avgdl = lengths.mean()
    if avgdl == 0:                                 # every document is empty
        return scores

    # One pass over the corpus: count only query terms per document.
    tfs = []                                       # per-document {term: tf}
    df = dict.fromkeys(terms, 0)
    for d in docs:
        c = Counter(t for t in d if t in qset)
        tfs.append(c)
        for t in c:
            df[t] += 1

    idf = {t: math.log((n - df[t] + 0.5) / (df[t] + 0.5) + 1.0) for t in terms if df[t]}
    if not idf:
        return scores

    # Length normalisation is shared by all terms of a document: compute once.
    norm = k1 * (1.0 - b + b * lengths / avgdl)

    for i, c in enumerate(tfs):
        if not c:
            continue
        ni = norm[i]
        s = 0.0
        for t, tf in c.items():
            s += idf[t] * (tf * (k1 + 1.0)) / (tf + ni)
        scores[i] = s
    return scores