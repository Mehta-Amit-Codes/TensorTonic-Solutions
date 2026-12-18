def gradient_descent_quadratic(a: float, b: float, c: float, x0: float, lr: float, steps: int) -> float:
    """
    Returns the final scalar x after the requested iterations.
    """
    x = float(x0)
    two_a = 2.0 * a          # f'(x) = 2ax + b ; the constant c has no effect on the gradient
    for _ in range(steps):
        x -= lr * (two_a * x + b)
    return float(x)