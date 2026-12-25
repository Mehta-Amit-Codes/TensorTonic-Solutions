import torch
import torch.nn.functional as F

def compact_policy_value_network(
    x: torch.Tensor,
    trunk_weight: torch.Tensor,
    trunk_scale: torch.Tensor,
    trunk_shift: torch.Tensor,
    residual_parameters: list[dict],
    head_parameters: dict,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns: float32 tensors (policy_logits, values), shaped (B, N*N+1) and (B,).
    """
    dev = x.device
    to = lambda t: torch.as_tensor(t).to(device=dev, dtype=torch.float32)   # cast helper

    def bn(z, scale, shift):                                    # manual batch-stat normalization
        var, mu = torch.var_mean(z, dim=(0, 2, 3), unbiased=False, keepdim=True)  # population var, mean
        z = (z - mu) * torch.rsqrt(var + epsilon)               # normalize (works even with 1 value/channel)
        return z * to(scale).view(1, -1, 1, 1) + to(shift).view(1, -1, 1, 1)      # per-channel scale, shift

    with torch.no_grad():                                       # inference only, no autograd graph
        h = F.relu(bn(F.conv2d(to(x), to(trunk_weight), padding=1),
                      trunk_scale, trunk_shift))                # trunk: conv -> BN -> ReLU

        for blk in residual_parameters:                         # residual blocks in the given order
            r = F.relu(bn(F.conv2d(h, to(blk["conv1_weight"]), padding=1),
                          blk["scale1"], blk["shift1"]))        # conv1 -> BN1 -> ReLU
            r = bn(F.conv2d(r, to(blk["conv2_weight"]), padding=1),
                   blk["scale2"], blk["shift2"])                # conv2 -> BN2 (no ReLU yet)
            h = F.relu(h + r)                                   # shortcut add, then ReLU

        hp = head_parameters
        p = F.relu(bn(F.conv2d(h, to(hp["policy_conv_weight"])),
                      hp["policy_scale"], hp["policy_shift"])).flatten(1)   # policy 1x1 conv, channel-row-col order
        logits = F.linear(p, to(hp["policy_linear_weight"]),
                          to(hp["policy_linear_bias"]))                     # raw logits (B, N*N+1)

        v = F.relu(bn(F.conv2d(h, to(hp["value_conv_weight"])),
                      hp["value_scale"], hp["value_shift"])).flatten(1)     # value 1x1 conv
        v = F.relu(F.linear(v, to(hp["value_hidden_weight"]),
                            to(hp["value_hidden_bias"])))                   # hidden layer + ReLU
        v = torch.tanh(F.linear(v, to(hp["value_output_weight"]),
                                to(hp["value_output_bias"]))).squeeze(-1)   # tanh scalar, shape (B,)

    return logits, v