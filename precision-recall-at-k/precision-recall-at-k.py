def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:
    """
    Returns [precision, recall] as a list of two floats.
    """
    rel = set(relevant)
    hits = len(set(recommended[:k]) & rel)
    return [hits / k, hits / len(rel)]