"""Fit an output grid as an exact readout of alternative scene partitions."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np

from rc27.concepts import components, orient


def spans(length, cuts):
    boundaries = [-1, *cuts, length]
    return tuple((left + 1, right) for left, right in zip(boundaries, boundaries[1:])
                 if right > left + 1)


@dataclass(frozen=True)
class Layout:
    kind: str
    parameter: tuple

    def parse(self, grid):
        if self.kind == 'components':
            return component_panels(grid, *self.parameter)
        if self.kind == 'separator':
            ink, axis = self.parameter
            row_cuts = np.flatnonzero(np.all(grid == ink, axis=1)) if axis != 'column' else ()
            col_cuts = np.flatnonzero(np.all(grid == ink, axis=0)) if axis != 'row' else ()
            rows, cols = spans(len(grid), row_cuts), spans(grid.shape[1], col_cuts)
            if not rows or not cols or len(rows) * len(cols) < 2:
                return None
        else:
            height, width = self.parameter
            if self.kind == 'count':
                if grid.shape[0] % height or grid.shape[1] % width:
                    return None
                height, width = grid.shape[0] // height, grid.shape[1] // width
            elif grid.shape[0] % height or grid.shape[1] % width:
                return None
            rows = tuple((start, start + height) for start in range(0, grid.shape[0], height))
            cols = tuple((start, start + width) for start in range(0, grid.shape[1], width))
        if len(rows) * len(cols) > 160:
            return None
        return tuple(tuple(grid[r1:r2, c1:c2] for c1, c2 in cols) for r1, r2 in rows)


def component_panels(grid, bg, separated):
    objects = components(grid, bg, separated=separated, diagonal=1)
    if not 2 <= len(objects) <= 64:
        return None
    lookup = {(obj['top'], obj['left']): obj['patch'] for obj in objects}
    rows = sorted({row for row, _ in lookup})
    columns = sorted({col for _, col in lookup})
    if len(lookup) != len(objects) or len(lookup) != len(rows) * len(columns):
        return None
    return tuple(tuple(lookup[row, col] for col in columns) for row in rows)


def layouts(inputs, targets):
    colors = set.intersection(*(set(int(color) for color in np.unique(grid)) for grid in inputs))
    common_lines = set.intersection(*(
        {int(line[0]) for axis in (grid, grid.T) for line in axis if np.all(line == line[0])}
        for grid in inputs))
    for color, axis in product(sorted(common_lines), ('both', 'row', 'column')):
        yield Layout('separator', (color, axis))
    for bg, separated in product(sorted(colors), (False, True)):
        yield Layout('components', (bg, separated))

    counts, steps = set(), set()
    for swap in (False, True):
        dimensions = [target.shape[::-1] if swap else target.shape for target in targets]
        inferred = []
        for grid, (height, width) in zip(inputs, dimensions):
            if (height * width < 2 or grid.shape[0] % height or grid.shape[1] % width
                    or grid.shape == (height, width)):
                break
            inferred.append((grid.shape[0] // height, grid.shape[1] // width))
        if len(inferred) == len(inputs):
            if len(set(dimensions)) == 1:
                counts.add(dimensions[0])
            if len(set(inferred)) == 1:
                steps.add(inferred[0])
    for count in sorted(counts):
        yield Layout('count', count)
    for size in sorted(steps):
        yield Layout('size', size)


COLORS = ('first', 'last', 'center', 'dominant', 'ink', 'rare_ink')
FEATURES = ('area', 'count', 'colors', 'parity', 'ink_count', 'height', 'width',
            'shape', 'horizontal_symmetry', 'vertical_symmetry')


@lru_cache(maxsize=4096)
def fields(pixels, shape, bg):
    data = np.frombuffer(pixels, dtype=np.int16).reshape(shape)
    counts = Counter(map(int, data.ravel()))
    ink = counts.copy()
    ink.pop(bg, None)
    ranked = ink.most_common()
    indicator = data != bg
    row, col = np.argwhere(indicator).T
    footprint = tuple(zip((row-row.min()).tolist(), (col-col.min()).tolist())) if len(row) else ()
    values = (int(data[0, 0]), int(data[-1, -1]), int(data[(shape[0]-1)//2, (shape[1]-1)//2]),
              counts.most_common(1)[0][0], ranked[0][0] if ranked else bg, ranked[-1][0] if ranked else bg,
              data.size, sum(ink.values()), len(ink), sum(ink.values()) % 2, ranked[0][1] if ranked else 0,
              shape[0], shape[1], footprint, np.array_equal(indicator, indicator[::-1]),
              np.array_equal(indicator, indicator[:, ::-1]))
    return dict(zip(COLORS + FEATURES, values))


def background(grid, mode):
    return 0 if mode == 'zero' else int(np.bincount(grid.ravel()).argmax())


def measures(panels, grid, bg_mode):
    bg = background(grid, bg_mode)
    values = [[fields(panel.astype(np.int16).tobytes(), panel.shape, bg) for panel in row]
              for row in panels]
    return {name: [[cell[name] for cell in row] for row in values] for name in COLORS + FEATURES}


def as_matrix(values):
    height, width = len(values), len(values[0])
    matrix = np.empty((height, width), dtype=object)
    for row in range(height):
        for col in range(width):
            matrix[row, col] = values[row][col]
    return matrix


def mapping(projections, targets, direct):
    fitted = {}
    for projected, target in zip(projections, targets):
        for key, color in zip(projected.flat, target.flat):
            color = int(color)
            if (direct and key != color) or (key in fitted and fitted[key] != color):
                return None
            fitted[key] = color
    return fitted


def solve(train, queries, multi=True):
    inputs, targets = map(list, zip(*[(np.asarray(x), np.asarray(y)) for x, y in train]))
    queries = [np.asarray(query) for query in queries]
    if not any(grid.shape != output.shape for grid, output in zip(inputs, targets)):
        return {}
    if any(output.size > grid.size or output.size > 160 for grid, output in zip(inputs, targets)):
        return {}

    options = {}
    for layout in layouts(inputs, targets):
        if not multi and layout.kind != 'components':
            continue
        frames = [layout.parse(grid) for grid in inputs + queries]
        if any(frame is None for frame in frames):
            continue
        frame_shapes = [(len(frame), len(frame[0])) for frame in frames[:len(inputs)]]
        direct = all(shape == target.shape for shape, target in zip(frame_shapes, targets))
        swapped = all(shape[::-1] == target.shape for shape, target in zip(frame_shapes, targets))
        if not direct and not swapped:
            continue
        for bg_mode in ('zero', 'dominant'):
            scenes = [measures(frame, grid, bg_mode) for frame, grid in zip(frames, inputs + queries)]
            for feature in COLORS + FEATURES:
                base = [as_matrix(scene[feature]) for scene in scenes]
                for code in (code for code in range(8) if (swapped if code % 2 else direct)):
                    evidence = [orient(values, code) for values in base[:len(inputs)]]
                    for readout in ((True, False) if feature in COLORS else (False,)):
                        match = mapping(evidence, targets, direct=readout)
                        if match is None:
                            continue
                        query_values = [orient(values, code) for values in base[len(inputs):]]
                        if not readout and any(key not in match for values in query_values for key in values.flat):
                            continue
                        outputs = tuple(tuple(tuple(int(key) if readout else match[key] for key in row)
                                              for row in values) for values in query_values)
                        cost = 4 + int(layout.kind == 'components') + int(code != 0)
                        cost += 0 if readout else 1 + len(match)
                        if outputs not in options or cost < options[outputs][0]:
                            options[outputs] = cost, {'layout': layout.kind, 'parameters': layout.parameter,
                                                       'background': bg_mode, 'orientation': code,
                                                       'field': feature, 'palette': None if readout else list(match.items())}
    return options
