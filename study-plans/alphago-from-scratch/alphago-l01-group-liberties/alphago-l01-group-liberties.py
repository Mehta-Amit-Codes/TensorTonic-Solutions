import numpy as np   # kept for the problem's NumPy requirement; the search itself needs no array copy

def go_group_liberties(board: list, row: int, col: int) -> tuple:
    """
    Returns: a tuple of two sorted coordinate lists: group and liberties.
    """
    n = len(board)                                   # board is square
    color = board[row][col]                          # colour of the group
    start = row * n + col                            # one int per cell: r*n + c
    seen = {start}                                   # visited stones AND liberties (dedupes shared liberties)
    stack, group, libs = [start], [], []
    while stack:                                     # iterative DFS, no recursion limit
        i = stack.pop()
        group.append(i)                              # stone belongs to the group
        r, c = divmod(i, n)                          # back to row, col
        if r:                                        # up neighbour exists
            j = i - n
            if j not in seen:
                v = board[r - 1][c]
                if v == color: seen.add(j); stack.append(j)     # same colour: grow group
                elif v == 0: seen.add(j); libs.append(j)        # empty: liberty
        if r + 1 < n:                                # down neighbour exists
            j = i + n
            if j not in seen:
                v = board[r + 1][c]
                if v == color: seen.add(j); stack.append(j)
                elif v == 0: seen.add(j); libs.append(j)
        if c:                                        # left neighbour exists
            j = i - 1
            if j not in seen:
                v = board[r][c - 1]
                if v == color: seen.add(j); stack.append(j)
                elif v == 0: seen.add(j); libs.append(j)
        if c + 1 < n:                                # right neighbour exists
            j = i + 1
            if j not in seen:
                v = board[r][c + 1]
                if v == color: seen.add(j); stack.append(j)
                elif v == 0: seen.add(j); libs.append(j)
    group.sort(); libs.sort()                        # r*n + c order == row-then-column order
    return [list(divmod(i, n)) for i in group], [list(divmod(i, n)) for i in libs]