import numpy as np

def go_group_liberties(board: list, row: int, col: int) -> tuple:
    """
    Returns: a tuple of two sorted coordinate lists: group and liberties.
    """
    grid = np.asarray(board, dtype=int)
    rows, cols = grid.shape
    color = int(grid[row, col])

    if color == 0:
        return ([], [])

    visited = {(row, col)}
    liberties = set()
    stack = [(row, col)]

    while stack:
        r, c = stack.pop()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                val = int(grid[nr, nc])
                if val == color and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    stack.append((nr, nc))
                elif val == 0:
                    liberties.add((nr, nc))

    group_list = [[int(r), int(c)] for r, c in sorted(visited)]
    liberty_list = [[int(r), int(c)] for r, c in sorted(liberties)]

    return (group_list, liberty_list)
