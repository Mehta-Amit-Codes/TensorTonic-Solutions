import torch

def isoflop_optimal_frontier(compute_budgets: torch.Tensor, parameter_counts: torch.Tensor, terminal_losses: torch.Tensor) -> dict:
    """
    Returns a dict: optima (list of dicts), frontier_scale, frontier_exponent.
    """
    C = compute_budgets.to(torch.float64)
    x = torch.log(parameter_counts.to(torch.float64))         # (R, P) log parameter counts
    y = terminal_losses.to(torch.float64)                     # (R, P)

    # Fit all R quadratics in one batched least-squares solve.
    # Centering x per row keeps the Vandermonde system well conditioned
    # (log N can be ~20, so x^2 would otherwise dwarf the constant column).
    mu = x.mean(dim=1, keepdim=True)
    xc = x - mu
    V = torch.stack([xc * xc, xc, torch.ones_like(xc)], dim=-1)          # (R, P, 3)
    coef = torch.linalg.lstsq(V, y.unsqueeze(-1)).solution.squeeze(-1)   # (R, 3)
    a, b, c = coef[:, 0], coef[:, 1], coef[:, 2]

    # Vertex of the centered quadratic, shifted back to log-parameter space.
    x_star = -b / (2.0 * a) + mu.squeeze(1)
    n_opt = torch.exp(x_star)
    tokens = C / (6.0 * n_opt)
    loss = c - b * b / (4.0 * a)              # value of the quadratic at its vertex

    # Frontier: unweighted least-squares line  log N* = log k + alpha * log C
    # (closed-form simple regression, O(R)).
    lc = torch.log(C)
    dc = lc - lc.mean()
    alpha = (dc * (x_star - x_star.mean())).sum() / (dc * dc).sum()
    log_k = x_star.mean() - alpha * lc.mean()

    # One host transfer per quantity (not one per budget).
    comp_l, n_l, tok_l, loss_l = C.tolist(), n_opt.tolist(), tokens.tolist(), loss.tolist()
    optima = [
        {"compute": float(cc), "parameters": float(nn), "tokens": float(tt), "loss": float(ll)}
        for cc, nn, tt, ll in zip(comp_l, n_l, tok_l, loss_l)
    ]
    return {
        "optima": optima,
        "frontier_scale": float(torch.exp(log_k)),
        "frontier_exponent": float(alpha),
    }