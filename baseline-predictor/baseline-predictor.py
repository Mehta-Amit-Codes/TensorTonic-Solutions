def baseline_predict(ratings_matrix: list, target_pairs: list) -> list:
    """
    Returns the baseline predictions for the requested user-item pairs.
    """
    n_users = len(ratings_matrix)
    n_items = len(ratings_matrix[0])

    user_sum = [0.0] * n_users
    user_cnt = [0] * n_users
    item_sum = [0.0] * n_items
    item_cnt = [0] * n_items
    total = 0.0
    count = 0

    for u, row in enumerate(ratings_matrix):
        for i, r in enumerate(row):
            if r != 0:
                user_sum[u] += r
                user_cnt[u] += 1
                item_sum[i] += r
                item_cnt[i] += 1
                total += r
                count += 1

    mu = total / count  # count >= 1 is guaranteed

    user_bias = [
        (user_sum[u] / user_cnt[u] - mu) if user_cnt[u] else 0.0
        for u in range(n_users)
    ]
    item_bias = [
        (item_sum[i] / item_cnt[i] - mu) if item_cnt[i] else 0.0
        for i in range(n_items)
    ]

    return [round(mu + user_bias[u] + item_bias[i], 6) for u, i in target_pairs]