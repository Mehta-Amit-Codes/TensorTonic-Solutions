import math
import torch

def pairwise_elo_fit(
    num_models: int, model_a: torch.Tensor, model_b: torch.Tensor,
    outcomes: torch.Tensor, steps: int, learning_rate: int | float,
) -> dict:
    """
    Returns a dict: ratings, rankings, fitted_probabilities, component_ids (tensors), connected (bool).
    """
    dev = outcomes.device
    f64 = torch.float64
    N = int(num_models)
    a = model_a.to(torch.int64)                          # no copy if already int64; inputs are never written to
    b = model_b.to(torch.int64)
    y = outcomes.to(f64)
    M = y.numel()
    c = math.log(10.0) / 400.0                           # ln10 / 400

    ratings = torch.zeros(N, dtype=f64, device=dev)

    with torch.no_grad():
        if M > 0 and steps > 0:
            k = float(learning_rate) * c / M             # eta * ln10 / (400 M)
            yc = y - 0.5                                 # centred outcomes: -0.5, 0, +0.5
            half_c = 0.5 * c
            for _ in range(steps):
                d = ratings[b] - ratings[a]              # r_b - r_a for every comparison
                res = yc + 0.5 * torch.tanh(half_c * d)  # == y - p, written so mirror images are exactly opposite
                g = torch.zeros(N, dtype=f64, device=dev)
                g.index_add_(0, a, res)                  # +residual to model A
                g.index_add_(0, b, -res)                 # -residual to model B
                ratings.add_(g, alpha=k)                 # r += eta * g
                ratings.sub_(ratings.mean())             # keep the ratings centred

        if M > 0:
            probs = torch.sigmoid(-c * (ratings[b] - ratings[a]))    # 1 / (1 + 10^((r_b - r_a)/400)), stable
        else:
            probs = torch.zeros(0, dtype=f64, device=dev)

        rankings = torch.sort(ratings, descending=True, stable=True)[1]   # stable: equal ratings keep lower index first

    # connected components (union-find), numbered by smallest member index
    parent = list(range(N))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]                # path halving
            x = parent[x]
        return x
    if M > 0:
        for u, v in zip(a.tolist(), b.tolist()):
            ru, rv = find(u), find(v)
            if ru != rv:
                if ru < rv: parent[rv] = ru
                else: parent[ru] = rv
    label, ids, comp = 0, {}, [0] * N
    for i in range(N):                                   # scanning in model order numbers components by smallest index
        root = find(i)
        if root not in ids:
            ids[root] = label
            label += 1
        comp[i] = ids[root]

    return {
        "ratings": ratings,
        "rankings": rankings,
        "fitted_probabilities": probs,
        "component_ids": torch.tensor(comp, dtype=torch.int64, device=dev),
        "connected": label == 1,
    }