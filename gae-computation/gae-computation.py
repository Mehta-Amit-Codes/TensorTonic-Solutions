
def gae(rewards: list, values: list, gamma: float, lam: float) -> list:
    """
    Returns the generalized advantage estimate at every timestep.
    """
    n = len(rewards)
    advantages = [0.0] * n

    discount = gamma * lam
    next_advantage = 0.0

    for t in range(n - 1, -1, -1):
        delta = rewards[t] + gamma * values[t + 1] - values[t]

        next_advantage = delta + discount * next_advantage

        advantages[t] = next_advantage

    return advantages
