import torch

def neuron_backward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:
    """
    Returns a tuple of tensors: output, input gradients, weight gradients, bias gradient.
    """
    with torch.no_grad():                                    # gradients are computed by hand, no autograd
        a = (inputs * weights).sum() + bias                  # preactivation (0-d); an empty vector sums to 0
        y = torch.tanh(a)                                    # neuron output
        delta = upstream_gradient * (1 - y * y)              # dL/da = g * (1 - y^2)
        dx = delta * weights                                 # dL/dx_i = delta * w_i
        dw = delta * inputs                                  # dL/dw_i = delta * x_i
    return y, dx, dw, delta                                  # delta is also dL/db