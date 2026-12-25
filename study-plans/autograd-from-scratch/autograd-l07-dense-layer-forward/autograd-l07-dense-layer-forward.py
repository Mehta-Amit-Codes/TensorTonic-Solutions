import torch

def dense_layer_forward(inputs: torch.Tensor, weight_matrix: torch.Tensor, biases: torch.Tensor, nonlinear: bool) -> torch.Tensor:
    """
    Returns an output vector in neuron order, preserving input dtype and device.
    """
    a = torch.mv(weight_matrix, inputs)    # W @ x, shape (m,), a brand-new tensor
    a.add_(biases)                         # + b, in place on our own tensor (inputs untouched)
    if nonlinear:                          # optional tanh
        a.tanh_()                          # in place again, no extra allocation
    return a                               # shape (m,), same dtype and device as the inputs