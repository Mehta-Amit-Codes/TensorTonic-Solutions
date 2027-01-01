import math
import torch

def causal_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Returns the attention tensor with the same shape and dtype as q.
    """
    B, H, S, D = q.shape
    Hk = k.shape[1]
    G = H // Hk                                                   # query heads per key/value head

    with torch.no_grad():
        qf = q.float().reshape(B, Hk, G * S, D)                   # contiguous head groups: a view, K/V are never repeated
        kf = k.float()                                            # (B, Hk, S, D)
        vf = v.float()

        scores = torch.matmul(qf, kf.transpose(-1, -2))           # (B, Hk, G*S, S), one shared K per group
        scores.mul_(1.0 / math.sqrt(D))                           # in place on our own tensor
        mask = torch.ones(S, S, dtype=torch.bool, device=q.device).triu_(1)   # True where the key is in the future
        scores.view(B, Hk, G, S, S).masked_fill_(mask, float("-inf"))        # broadcast over B, Hk, G
        probs = torch.softmax(scores, dim=-1)                     # normalizes over key positions
        out = torch.matmul(probs, vf)                             # (B, Hk, G*S, D)

    return out.reshape(B, H, S, D).to(q.dtype)