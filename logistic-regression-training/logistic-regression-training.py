import math
import numpy as np

def _sigmoid(z):
    """
    Returns the sigmoid of one number.
    """
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    return math.exp(z) / (1 + math.exp(z))

def train_logistic_regression(X, y, lr=0.1, steps=1000):
    """
    Train logistic regression via gradient descent.
    Return (w, b).
    """
    X = [[float(value) for value in row] for row in X]
    y = [float(label) for label in y]
    n = len(X)
    d = len(X[0])
    w = [0.0] * d
    b = 0.0
    for _ in range(steps):
        grad_w = [0.0] * d
        grad_b = 0.0
        for row, target in zip(X, y):
            z = b
            for j in range(d):
                z += row[j] * w[j]
            error = _sigmoid(z) - target
            for j in range(d):
                grad_w[j] += error * row[j]
            grad_b += error
        for j in range(d):
            w[j] -= lr * grad_w[j] / n
        b -= lr * grad_b / n
    return np.array(w), b
