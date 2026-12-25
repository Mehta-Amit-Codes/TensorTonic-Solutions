import numpy as np

def adadelta_step(w: list, grad: list, E_grad_sq: list, E_update_sq: list, rho: float = 0.9, eps: float = 1e-6) -> dict:
    """
    Returns a dictionary with new_w, new_E_grad_sq, and new_E_update_sq.
    """
    w = np.asarray(w, dtype=float)                           # parameters
    g = np.asarray(grad, dtype=float)                        # gradients
    Eg = np.asarray(E_grad_sq, dtype=float)                  # running avg of g^2
    Eu = np.asarray(E_update_sq, dtype=float)                # running avg of dw^2

    new_Eg = rho * Eg + (1.0 - rho) * g * g                  # 1) update E[g^2]
    dw = -np.sqrt((Eu + eps) / (new_Eg + eps)) * g           # 2) step (one sqrt: sqrt(a)/sqrt(b) = sqrt(a/b))
    new_Eu = rho * Eu + (1.0 - rho) * dw * dw                # 3) update E[dw^2] with the new step
    return {
        "new_w": w + dw,                                     # 4) apply the step
        "new_E_grad_sq": new_Eg,
        "new_E_update_sq": new_Eu,
    }