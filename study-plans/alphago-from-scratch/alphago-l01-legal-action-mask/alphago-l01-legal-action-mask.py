import numpy as np

def legal_go_action_mask(board: list, player: int, seen_positions: list, consecutive_passes: int, move_count: int) -> np.ndarray:
    """
    Returns: a Boolean NumPy array of legality flags, with pass last.
    """
    b = np.asarray(board, dtype=np.int8)
    n = b.shape[0]
    N = n * n
    mask = np.zeros(N + 1, dtype=bool)
    if consecutive_passes >= 2 or move_count >= 2 * N:          # terminal state: nothing is legal
        return mask
    mask[N] = True                                              # pass is always legal in a non-terminal state

    cells = b.ravel().tolist()
    nbrs = []                                                   # neighbour indices of every point
    for i in range(N):
        r, c = divmod(i, n)
        nb = []
        if r: nb.append(i - n)
        if r < n - 1: nb.append(i + n)
        if c: nb.append(i - 1)
        if c < n - 1: nb.append(i + 1)
        nbrs.append(nb)

    # label every group once and count its liberties
    gid = [-1] * N
    members, libs = [], []
    for s in range(N):
        col = cells[s]
        if col == 0 or gid[s] != -1:
            continue
        g = len(members)
        stack, grp, lib = [s], [], set()
        gid[s] = g
        while stack:
            u = stack.pop()
            grp.append(u)
            for v in nbrs[u]:
                cv = cells[v]
                if cv == 0:
                    lib.add(v)
                elif cv == col and gid[v] == -1:
                    gid[v] = g
                    stack.append(v)
        members.append(grp)
        libs.append(len(lib))

    base = bytearray(b.tobytes())                               # int8 board as bytes (-1 becomes 255)
    cur_key = bytes(base)
    seen = {np.asarray(p, dtype=np.int8).tobytes() for p in seen_positions}
    seen.discard(cur_key)                                       # a stone is added, so the result never equals the current board
    pbyte = player & 0xFF

    for i in range(N):
        if cells[i] != 0:                                       # must be an empty point
            continue
        has_empty = False
        friendly_ok = False
        captured = set()
        for j in nbrs[i]:
            c = cells[j]
            if c == 0:
                has_empty = True                                # adjacent empty point = liberty
            elif c == player:
                if libs[gid[j]] >= 2:                           # friendly group keeps a liberty besides this point
                    friendly_ok = True
            elif libs[gid[j]] == 1:                             # opposing group whose last liberty is this point
                captured.add(gid[j])
        if not (has_empty or friendly_ok or captured):          # suicide
            continue
        if seen:                                                # positional superko
            new = bytearray(base)
            new[i] = pbyte
            for g in captured:
                for s in members[g]:
                    new[s] = 0                                  # remove captured stones
            if bytes(new) in seen:
                continue
        mask[i] = True
    return mask