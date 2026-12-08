"""Generate scene views whose dimensions agree with all demonstrations."""
from dataclasses import dataclass
from itertools import product

import numpy as np

from rc27.concepts import components, orient


def dominant(grid):
    counts = np.bincount(grid.ravel(), minlength=10)
    return int(next(color for color in grid.ravel() if counts[color] == counts.max()))


def bbox(mask):
    points = np.argwhere(mask)
    if not len(points):
        return None
    low, high = points.min(axis=0), points.max(axis=0)+1
    return tuple(slice(a, b) for a, b in zip(low, high))


@dataclass(frozen=True)
class View:
    kind: str
    parameter: tuple = ()

    def project(self, grid):
        if self.kind == 'grid':
            return (grid,)
        if self.kind == 'turn':
            return (orient(grid, self.parameter[0]),)
        if self.kind == 'foreground':
            bg = 0 if self.parameter[0] == 'zero' else dominant(grid)
            box = bbox(grid != bg)
            return (grid[box],) if box is not None else None
        if self.kind == 'color':
            box = bbox(grid == self.parameter[0])
            return (grid[box],) if box is not None else None
        if self.kind == 'object':
            bg_mode, separated, largest = self.parameter
            bg = 0 if bg_mode == 'zero' else dominant(grid)
            pieces = components(grid, bg, separated=separated, diagonal=1)
            if not pieces:
                return None
            extent = (max if largest else min)(piece['area'] for piece in pieces)
            matching = [piece for piece in pieces if piece['area'] == extent]
            if len(matching) != 1:
                return None
            piece = matching[0]
            return grid[piece['box']], piece['patch']
        if self.kind == 'panels':
            axis, gap = self.parameter
            extent = grid.shape[axis]-gap
            if extent < 2 or extent % 2:
                return None
            low, high = extent//2, extent//2+gap
            if axis == 0:
                return grid[:low], grid[high:]
            return grid[:, :low], grid[:, high:]
        if self.kind == 'scale':
            ys, xs, style = self.parameter
            if max(grid.shape[0]*ys, grid.shape[1]*xs) > 30:
                return None
            if style == 'repeat':
                return (grid.repeat(ys, axis=0).repeat(xs, axis=1),)
            return (np.tile(grid, (ys, xs)),)
        raise ValueError(f'Unsupported scene view {self.kind}')


def views(before, after, queries, allow_geometry):
    """Filter scene projections by the demonstrated shape relations."""
    if all(before_row.shape == after_row.shape for before_row, after_row in zip(before, after)):
        yield View('grid'), [(grid,) for grid in before + queries]
        return
    if not allow_geometry:
        return
    options = [
        *(View('turn', (index,)) for index in (1, 3, 5, 7)),
        *(View('foreground', (mode,)) for mode in ('zero', 'dominant')),
        *(View('object', config) for config in product(('zero', 'dominant'), (True, False), (True, False))),
        *(View('panels', config) for config in product((0, 1), (0, 1))),
        *(View('scale', (*scale, style)) for scale, style in product(((1, 2), (2, 1), (2, 2), (3, 3)),
                                                                   ('repeat', 'tile'))),
    ]
    colors = set.intersection(*(set(int(color) for color in grid.ravel()) for grid in before))
    options.extend(View('color', (color,)) for color in sorted(colors))
    fingerprints = set()
    for spec in options:
        projected = [spec.project(grid) for grid in before]
        if any(value is None or value[0].shape != target.shape for value, target in zip(projected, after)):
            continue
        tests = [spec.project(grid) for grid in queries]
        if any(value is None for value in tests):
            continue
        combined = projected+tests
        key = tuple(tuple((board.shape, board.tobytes()) for board in planes) for planes in combined)
        if key in fingerprints:
            continue
        fingerprints.add(key)
        yield spec, combined
