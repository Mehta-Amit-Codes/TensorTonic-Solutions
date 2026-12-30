
def cache_aware_prefill_routing(request_token_counts, cached_prefix_lengths, worker_ids, worker_capacities):
    """
    Returns: dictionary containing assignments and worker loads
    """

    n = len(worker_ids)

    # Track total assigned tokens and uncached prefill load separately
    assigned_tokens = [0] * n
    worker_uncached_loads = [0] * n

    assignments = []

    for i, request_tokens in enumerate(request_token_counts):

        best_worker = -1
        best_score = None

        for j in range(n):

            cached = cached_prefix_lengths[i][j]

            # Check feasibility using FULL request length
            if assigned_tokens[j] + request_tokens > worker_capacities[j]:
                continue

            # Calculate uncached tokens
            uncached = request_tokens - cached

            # Ranking:
            # 1. Maximum cached prefix
            # 2. Minimum projected uncached load
            # 3. Maximum remaining capacity
            # 4. Minimum worker ID

            remaining = worker_capacities[j] - assigned_tokens[j] - request_tokens

            score = (
                -cached,
                worker_uncached_loads[j] + uncached,
                -remaining,
                worker_ids[j]
            )

            if best_score is None or score < best_score:
                best_score = score
                best_worker = j

        # Assign request if a feasible worker exists
        if best_worker == -1:
            assignments.append(-1)

        else:
            j = best_worker

            assignments.append(worker_ids[j])

            assigned_tokens[j] += request_tokens

            worker_uncached_loads[j] += (
                request_tokens - cached_prefix_lengths[i][j]
            )

    return {
        "assignments": assignments,
        "worker_uncached_loads": worker_uncached_loads
    }
