import numpy as np

def mc_policy_evaluation(episodes: list, gamma: float, n_states: int) -> np.ndarray:
    """
    Returns the state values as a NumPy array.
    """
    sums = [0.0] * n_states
    counts = [0] * n_states
    for ep in episodes:
        first = {}                                       # state -> return from its earliest visit in this episode
        G = 0.0
        for s, r in reversed(ep):                        # backward: G_t = r_t + gamma * G_{t+1}
            G = r + gamma * G
            first[int(s)] = G                            # an earlier-in-time visit overwrites, so the earliest one survives
        for s, g in first.items():
            sums[s] += g
            counts[s] += 1
    c = np.asarray(counts, dtype=np.float64)
    return np.where(c > 0, np.asarray(sums) / np.maximum(c, 1.0), 0.0)