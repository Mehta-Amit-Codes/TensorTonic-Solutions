import torch

def fit_data_power_law(data_sizes: torch.Tensor, losses: torch.Tensor, target_sizes: torch.Tensor, floor_candidates: torch.Tensor) -> dict:
    """
    Returns a dict: floor, coefficient, exponent, predictions (float64 tensor), rmse.
    """
    D = data_sizes.to(torch.float64)
    L = losses.to(torch.float64)
    E = floor_candidates.to(torch.float64)

    # A floor is eligible only if it lies strictly below every observed loss.
    eligible = E < L.min()

    # log(L - E) for all candidates at once, shape (F, n). Ineligible rows get a
    # harmless placeholder (1.0 -> log = 0) so no NaN/-inf leaks into the math.
    diff = L.unsqueeze(0) - E.unsqueeze(1)
    y = torch.log(torch.where(eligible.unsqueeze(1), diff, torch.ones_like(diff)))

    # Closed-form simple regression of y on x = log D. The x values are shared by
    # every candidate, so the slope is one matrix-vector product.
    x = torch.log(D)
    x_mean = x.mean()
    xc = x - x_mean
    b = (y @ xc) / (xc @ xc)                         # slope = -alpha, shape (F,)
    a = y.mean(dim=1) - b * x_mean                   # intercept = log A, shape (F,)

    # RMSE on the original loss scale: L_hat = E + exp(a + b log D).
    pred = E.unsqueeze(1) + torch.exp(a.unsqueeze(1) + b.unsqueeze(1) * x.unsqueeze(0))
    rmse = torch.sqrt(((pred - L.unsqueeze(0)) ** 2).mean(dim=1))

    # Valid fit: eligible, finite, positive exponent and positive finite coefficient.
    A = torch.exp(a)
    valid = eligible & torch.isfinite(a) & torch.isfinite(b) & (b < 0) \
            & torch.isfinite(A) & (A > 0) & torch.isfinite(rmse)
    rmse = torch.where(valid, rmse, torch.full_like(rmse, float("inf")))

    # First candidate that attains the minimum RMSE (exact ties keep input order).
    best = (rmse == rmse.min()).nonzero()[0, 0]

    a_b, b_b, E_b, r_b = a[best], b[best], E[best], rmse[best]
    alpha = -b_b
    coef = torch.exp(a_b)

    predictions = E_b + coef * torch.pow(target_sizes.to(torch.float64), -alpha)

    floor_v, coef_v, alpha_v, rmse_v = torch.stack([E_b, coef, alpha, r_b]).tolist()  # single host sync
    return {
        "floor": float(floor_v),
        "coefficient": float(coef_v),
        "exponent": float(alpha_v),
        "predictions": predictions,
        "rmse": float(rmse_v),
    }