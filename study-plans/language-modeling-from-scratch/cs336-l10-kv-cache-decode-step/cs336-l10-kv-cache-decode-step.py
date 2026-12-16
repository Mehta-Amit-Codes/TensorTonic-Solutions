import torch


def kv_cache_decode_step(
    query: torch.Tensor, new_key: torch.Tensor, new_value: torch.Tensor,
    key_cache: torch.Tensor, value_cache: torch.Tensor,
    num_query_heads: int, num_kv_heads: int,
) -> dict:
    """
    Returns a dict of tensors: output, new_key_cache, new_value_cache.
    """
    B, Hq, D = query.shape
    Hkv = num_kv_heads
    G = num_query_heads // Hkv
    dtype = query.dtype

    # Extended caches (fresh tensors, so the inputs are never modified).
    # The new token goes at position S; cat also works when S == 0.
    new_key_cache = torch.cat([key_cache, new_key.unsqueeze(2)], dim=2)
    new_value_cache = torch.cat([value_cache, new_value.unsqueeze(2)], dim=2)

    # float32 attention arithmetic (no copy for float32 inputs).
    k = new_key_cache.to(torch.float32)      # (B, Hkv, S+1, D)
    v = new_value_cache.to(torch.float32)    # (B, Hkv, S+1, D)

    # Query head h*G + g -> (kv head h, group slot g). Groups are contiguous,
    # so a plain reshape works (it also copes with noncontiguous input).
    # Fold 1/sqrt(D) into q: G*D elements, far cheaper than scaling the scores.
    q = query.reshape(B, Hkv, G, D).to(torch.float32) * (D ** -0.5)

    # Batched matmul over the (G, D) block of each KV head: K and V are read
    # once and never repeated G times.
    scores = torch.matmul(q, k.transpose(-1, -2))   # (B, Hkv, G, S+1)
    attn = torch.softmax(scores, dim=-1)            # includes the new token
    out = torch.matmul(attn, v)                     # (B, Hkv, G, D)

    return {
        "output": out.reshape(B, Hq, D).to(dtype),
        "new_key_cache": new_key_cache,
        "new_value_cache": new_value_cache,
    }