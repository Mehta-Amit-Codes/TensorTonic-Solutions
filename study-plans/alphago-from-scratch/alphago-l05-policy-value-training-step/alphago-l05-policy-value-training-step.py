import torch
import torch.nn.functional as F

def policy_value_training_step(
    features: torch.Tensor,
    policy_weight: torch.Tensor,
    policy_bias: torch.Tensor,
    value_weight: torch.Tensor,
    value_bias: torch.Tensor,
    target_policies: torch.Tensor,
    target_values: torch.Tensor,
    learning_rate: float,
    l2_coefficient: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns detached float32 tensors: loss, policy weight/bias, value weight/bias.
    """
    with torch.enable_grad():
        # Leaf copies: the caller's tensors are never touched or given a grad.
        dev = features.device
        Wp = policy_weight.detach().clone().to(torch.float32).requires_grad_(True)
        bp = policy_bias.detach().clone().to(torch.float32).requires_grad_(True)
        wv = value_weight.detach().clone().to(torch.float32).requires_grad_(True)
        bv = torch.as_tensor(value_bias, dtype=torch.float32, device=dev) \
                  .detach().clone().requires_grad_(True)       # keeps () or (1,) shape

        X = features.detach().to(torch.float32)
        pi = target_policies.detach().to(torch.float32)
        z = target_values.detach().to(torch.float32)

        # Policy head: soft-target cross-entropy via log_softmax (numerically stable).
        log_p = F.log_softmax(X @ Wp.T + bp, dim=1)
        policy_loss = -(pi * log_p).sum(dim=1).mean()

        # Value head: tanh regression with mean squared error.
        v = torch.tanh(X @ wv + bv)
        value_loss = ((v - z) ** 2).mean()

        # L2 over both weights and both biases.
        l2 = (Wp * Wp).sum() + (bp * bp).sum() + (wv * wv).sum() + (bv * bv).sum()

        loss = policy_loss + value_loss + l2_coefficient * l2

        # One gradient call for all four parameters, all from the same original loss.
        g_Wp, g_bp, g_wv, g_bv = torch.autograd.grad(loss, (Wp, bp, wv, bv))

    with torch.no_grad():
        new_Wp = Wp - learning_rate * g_Wp
        new_bp = bp - learning_rate * g_bp
        new_wv = wv - learning_rate * g_wv
        new_bv = bv - learning_rate * g_bv

    return loss.detach(), new_Wp.detach(), new_bp.detach(), new_wv.detach(), new_bv.detach()