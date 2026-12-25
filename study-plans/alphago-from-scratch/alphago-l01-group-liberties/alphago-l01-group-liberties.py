import numpy as np

def go_group_liberties(board: list, row: int, col: int) -> tuple:
    """
    Returns: a tuple of two sorted coordinate lists: group and liberties.
    """
    b = np.pad(np.asarray(board, dtype=np.int8), 1, constant_values=2)  # sentinel border, input untouched
    W = b.shape[1]                                   # padded row width
    cells = b.ravel().tolist()                       # flat python list = fastest scalar access
    start = (row + 1) * W + (col + 1)                # flat index of the starting stone
    color = cells[start]                             # colour of the group
    seen = bytearray(len(cells))                     # visited marks for stones AND liberties
    seen[start] = 1
    stack, group, libs = [start], [], []
    while stack:                                     # iterative DFS, no recursion limit issues
        i = stack.pop()
        group.append(i)                              # stone belongs to the group
        for j in (i - W, i + W, i - 1, i + 1):       # up, down, left, right
            if seen[j]:
                continue                             # already handled
            c = cells[j]
            if c == color:                           # same colour: grow the group
                seen[j] = 1
                stack.append(j)
            elif c == 0:                             # empty: a liberty
                seen[j] = 1                          # marking it dedupes shared liberties
                libs.append(j)
            # opposite colour or border: ignore
    group.sort()                                     # flat order == row-then-column order
    libs.sort()
    f = lambda L: [[i // W - 1, i % W - 1] for i in L]   # back to real (row, col)
    return f(group), f(libs)