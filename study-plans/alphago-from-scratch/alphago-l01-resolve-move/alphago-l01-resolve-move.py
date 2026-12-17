import numpy as np

def resolve_go_action(board: list, player: int, action: int, consecutive_passes: int, move_count: int) -> tuple:
    """
    Returns: a tuple: next board, player, captures, consecutive passes, move count, terminal.
    """
    n = len(board)
    area = n * n
    # Flat Python list: cheaper indexing than NumPy scalars for small flood fills.
    cells = [int(v) for row in board for v in row]

    captured = 0
    if action == area:                          # pass: board untouched
        passes = consecutive_passes + 1
    else:
        passes = 0
        cells[action] = player
        opp = -player
        r, c = divmod(action, n)

        seen = bytearray(area)                  # shared: no group is explored twice
        nbrs = []
        if r > 0:
            nbrs.append(action - n)
        if r < n - 1:
            nbrs.append(action + n)
        if c > 0:
            nbrs.append(action - 1)
        if c < n - 1:
            nbrs.append(action + 1)

        for start in nbrs:
            if cells[start] != opp or seen[start]:
                continue
            # Iterative flood fill of the opposing group, tracking liberties.
            group = [start]
            seen[start] = 1
            has_liberty = False
            i = 0
            while i < len(group):
                p = group[i]
                i += 1
                pr, pc = divmod(p, n)
                if pr > 0:
                    q = p - n
                    v = cells[q]
                    if v == 0:
                        has_liberty = True
                    elif v == opp and not seen[q]:
                        seen[q] = 1
                        group.append(q)
                if pr < n - 1:
                    q = p + n
                    v = cells[q]
                    if v == 0:
                        has_liberty = True
                    elif v == opp and not seen[q]:
                        seen[q] = 1
                        group.append(q)
                if pc > 0:
                    q = p - 1
                    v = cells[q]
                    if v == 0:
                        has_liberty = True
                    elif v == opp and not seen[q]:
                        seen[q] = 1
                        group.append(q)
                if pc < n - 1:
                    q = p + 1
                    v = cells[q]
                    if v == 0:
                        has_liberty = True
                    elif v == opp and not seen[q]:
                        seen[q] = 1
                        group.append(q)
            if not has_liberty:                 # no liberties left: capture
                for p in group:
                    cells[p] = 0
                captured += len(group)

    new_moves = move_count + 1
    terminal = passes >= 2 or new_moves >= 2 * area
    next_board = np.array(cells, dtype=int).reshape(n, n)
    return (next_board, -player, captured, passes, new_moves, bool(terminal))