import torch

def topk_moe_router(x: torch.Tensor, w_router: torch.Tensor, expert_outputs: torch.Tensor, shared_output: torch.Tensor, k: int) -> dict:
    """
    Returns tensors in a dict: output, selected_experts, selected_weights, token_fraction, probability_mass.
    """
    out_dtype = x.dtype                                          # results are cast back to this
    T = x.shape[0]
    E = w_router.shape[1]

    with torch.no_grad():                                        # inference only, no autograd graph
        scores = x.float() @ w_router.float()                    # (T, E) router scores in float32

        # stable descending sort: equal scores keep ascending expert index -> lower index wins ties
        sorted_scores, order = torch.sort(scores, dim=1, descending=True, stable=True)
        top_scores = sorted_scores[:, :k]                        # (T, k) selected scores, descending
        top_idx = order[:, :k]                                   # (T, k) selected experts, int64

        alpha = torch.softmax(top_scores, dim=1)                 # (T, k) weights over the selected experts only

        # gather only the k chosen expert outputs, then cast just those (not the whole (T,E,Dout) tensor)
        idx = top_idx.unsqueeze(-1).expand(-1, -1, expert_outputs.shape[-1])    # (T, k, Dout)
        chosen = torch.gather(expert_outputs, 1, idx).float()    # (T, k, Dout)

        out = shared_output.float() + torch.bmm(alpha.unsqueeze(1), chosen).squeeze(1)   # (T, Dout)

        # load statistics
        token_fraction = torch.bincount(top_idx.reshape(-1), minlength=E).float() / T    # f_e
        probability_mass = torch.softmax(scores, dim=1).mean(dim=0)                      # m_e

    return {
        "output": out.to(out_dtype),
        "selected_experts": top_idx,                             # int64
        "selected_weights": alpha.to(out_dtype),
        "token_fraction": token_fraction.to(out_dtype),
        "probability_mass": probability_mass.to(out_dtype),
    }