from operator import mul

def value_iteration_step(values: list, transitions: list, rewards: list, gamma: float) -> list[float]:
    """
    Returns one updated floating-point value for every state.
    """
    out = []
    for t_s, r_s in zip(transitions, rewards):          # per state
        best = None
        for row, r in zip(t_s, r_s):                    # per action
            q = r + gamma * sum(map(mul, row, values))  # R(s,a) + gamma * sum_s' T(s,a,s') V(s')
            if best is None or q > best:
                best = q
        out.append(float(best))
    return out