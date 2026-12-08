"""Invert output renderings when every demonstration supplies an exact witness."""
from collections import deque

import numpy as np

from .programs import Scene, edit


OPTIONS = (('tile', 2), ('tile', 3), ('scale', 2), ('scale', 3), ('mirror', 0), ('mirror', 1))


def reduce(grid, operation):
    name, arg = operation
    h, w = grid.shape
    if name == 'mirror':
        if grid.shape[arg] % 2:
            return None
        small = np.split(grid, 2, axis=arg)[0]
    else:
        if h % arg or w % arg:
            return None
        small = grid[::arg, ::arg] if name == 'scale' else grid[:h//arg, :w//arg]
    full = edit(Scene(small), operation)
    return small if full is not None and np.array_equal(full.grid, grid) else None


def render_targets(targets, depth=2):
    queue = deque([((), targets)])
    seen = set()
    while queue and len(seen) < 14:
        suffix, current = queue.popleft()
        key = tuple((board.shape, board.tobytes()) for board in current)
        if key in seen:
            continue
        seen.add(key)
        yield suffix, current
        if len(suffix) < depth:
            for operation in OPTIONS:
                less = tuple(reduce(board, operation) for board in current)
                if all(board is not None for board in less):
                    queue.append(((operation,) + suffix, less))
