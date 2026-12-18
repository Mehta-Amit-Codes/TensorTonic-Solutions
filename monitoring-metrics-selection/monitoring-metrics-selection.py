import math
import heapq


def compute_monitoring_metrics(system_type: str, y_true: list, y_pred: list) -> dict:
    """
    Returns a dictionary of metrics.
    """
    n = len(y_true)

    if system_type == "classification":
        # One pass over the data, counting the confusion matrix.
        tp = fp = fn = tn = 0
        for t, p in zip(y_true, y_pred):
            if t:
                if p:
                    tp += 1
                else:
                    fn += 1
            elif p:
                fp += 1
            else:
                tn += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "accuracy": (tp + tn) / n,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    if system_type == "regression":
        abs_sum = 0.0
        sq_sum = 0.0
        for t, p in zip(y_true, y_pred):
            e = t - p
            abs_sum += abs(e)
            sq_sum += e * e
        return {"mae": abs_sum / n, "rmse": math.sqrt(sq_sum / n)}

    if system_type == "ranking":
        # Top 3 by descending score; ties keep input order (nlargest is stable
        # in the same way as sorted(..., reverse=True)). O(n log 3), no full sort.
        top = heapq.nlargest(3, range(n), key=y_pred.__getitem__)
        hits = sum(1 for i in top if y_true[i])
        relevant = sum(1 for t in y_true if t)
        return {
            "precision_at_3": hits / 3,
            "recall_at_3": hits / relevant if relevant else 0.0,
        }

    raise ValueError(f"Unknown system_type: {system_type}")