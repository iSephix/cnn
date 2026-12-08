"""Bind scene-local marks to a geometric address, then execute a small renderer."""

from collections import Counter, defaultdict
from itertools import groupby

import numpy as np

from rc27.concepts import components
from rc31.predict import data


def stencil_palette(grid):
    """Use a color key as a periodic sequence inside sloped stencils."""
    colors = Counter(grid[grid != 0].tolist())
    if len(colors) < 3:
        return None
    ink, count = colors.most_common(1)[0]
    if count < 9 or any(n != 1 for color, n in colors.items() if color != ink):
        return None
    key_r, key_c = np.where((grid != 0) & (grid != ink))
    if np.ptp(key_r) or np.any(np.diff(key_c) != 1):
        return None
    palette = grid[key_r, key_c]
    result = grid.copy()
    for stencil in components(np.where(grid == ink, ink, 0), 0, diagonal=1):
        box, mask = stencil['box'], stencil['mask']
        height, _ = mask.shape
        widths = mask.sum(axis=1)
        if height < 3 or widths[0] != widths[-1] or widths.max() <= widths[0]:
            return None
        starts = mask.argmax(axis=1)
        ends = mask.shape[1] - 1 - mask[:, ::-1].argmax(axis=1)
        if np.any(ends - starts + 1 != widths) or starts[0] == starts[-1]:
            return None
        reverse = starts[0] > starts[-1]
        if reverse:
            mask = mask[:, ::-1]
        starts = mask.argmax(axis=1)
        ends = starts + widths - 1
        if any(np.any((steps < 0) | (steps > 1))
               for steps in (np.diff(starts), np.diff(ends))):
            return None
        rows, cols = np.where(mask)
        phase = np.minimum(cols, ends[rows] - ends[0])
        target = result[box]
        if reverse:
            target = target[:, ::-1]
        target[rows, cols] = palette[phase % len(palette)]
    return result


def ranked_rails(grid):
    """Each cue count selects a rail of its hue by descending height."""
    if min(grid.shape) < 3 or np.count_nonzero(grid) < 8:
        return None
    height, _ = grid.shape
    rails = defaultdict(list)
    cues = grid.copy()
    for c, column in enumerate(grid.T):
        for foreground, cells in groupby(range(height), key=lambda r: column[r] != 0):
            if not foreground:
                continue
            run = list(cells)
            top, bottom = run[0], run[-1]
            cap = int(column[top])
            body = column[top + 1:bottom]
            if (bottom == height - 1 and len(run) >= 3 and column[bottom] == cap
                    and body[0] != cap and np.all(body == body[0])):
                rails[cap].append((len(run), c, top))
                cues[top:bottom + 1, c] = 0
    if not rails or not np.any(cues):
        return None
    ranks = Counter()
    for cue in components(cues, 0, separated=True, diagonal=1):
        if cue['top'] != 0:
            return None
        ranks[int(cue['patch'][cue['mask']][0])] += cue['area']
    if ranks.keys() != rails.keys() or all(len(items) < 2 for items in rails.values()):
        return None
    result = grid.copy()
    for color, rank in ranks.items():
        ordered = sorted(rails[color], key=lambda rail: -rail[0])
        if rank > len(ordered):
            return None
        length, col, top = ordered[rank - 1]
        if sum(rail[0] == length for rail in ordered) > 1:
            return None
        result[top:top + length, col] = color
    return result


def predict(task):
    """Return a candidate only when all exact-fit hypotheses agree on every query."""
    before, after, queries = data(task)
    if len(before) < 2 or any(source.shape != target.shape for source, target in zip(before, after)):
        return None
    hypotheses = []
    for model in (stencil_palette, ranked_rails):
        for turns in range(4):
            rendered = [model(np.rot90(grid, turns)) for grid in before]
            if any(grid is None or not np.array_equal(np.rot90(grid, -turns), target)
                   for grid, target in zip(rendered, after)):
                continue
            rendered = [model(np.rot90(grid, turns)) for grid in queries]
            if all(grid is not None for grid in rendered):
                hypotheses.append(dict(operator=model.__name__, turns=turns,
                                       grids=[np.rot90(grid, -turns).tolist() for grid in rendered]))
    if not hypotheses or any(item['grids'] != hypotheses[0]['grids'] for item in hypotheses):
        return None
    return hypotheses[0]
