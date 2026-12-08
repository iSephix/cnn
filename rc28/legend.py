"""Decode a palette legend on an exact grid of translated objects."""
from collections import defaultdict
from itertools import product

import numpy as np

from rc27.concepts import background, components, orient


def regular(positions):
    return len(positions) > 1 and len(set(np.diff(positions))) == 1


def frame(grid, bg_mode):
    bg = background(grid, bg_mode)
    objects = components(grid, bg)
    palettes = [np.unique(obj['patch'][obj['mask']]) for obj in objects]
    donors = [obj for obj, palette in zip(objects, palettes) if len(palette) > 1]
    if len(donors) != 1 or len(objects) < 5:
        return None
    donor = donors[0]
    if not donor['mask'].all():
        return None
    receivers = [obj for obj in objects if obj is not donor]
    first = receivers[0]
    if any(not np.array_equal(obj['patch'], first['patch']) for obj in receivers):
        return None

    # Each row has the same horizontal spacing. Its origin may shift linearly.
    by_row = defaultdict(list)
    for obj in receivers:
        by_row[obj['top']].append(obj)
    row_positions = sorted(by_row)
    if not regular(row_positions):
        return None
    rows = [sorted(by_row[pos], key=lambda obj: obj['left']) for pos in row_positions]
    columns = [[obj['left'] for obj in row] for row in rows]
    if not regular(columns[0]):
        return None
    origins = [row[0] for row in columns]
    relative = np.array(columns[0]) - origins[0]
    if any(len(row) != len(relative) or not np.array_equal(np.array(row) - origin, relative)
           for row, origin in zip(columns, origins)):
        return None
    if len(set(np.diff(origins))) != 1:
        return None
    return donor['patch'], rows


def paint(grid, layout, code):
    if layout is None:
        return None
    legend, rows = layout
    palette = orient(legend, code)
    if palette.shape != (len(rows), len(rows[0])):
        return None
    output = grid.copy()
    for row, inks in zip(rows, palette):
        for obj, ink in zip(row, inks):
            output[obj['box']][obj['mask']] = ink
    return output


def predict(task):
    if not task['train'] or not task['test'] or any('output' in query for query in task['test']):
        raise ValueError('Expected demonstrations and unlabeled queries')
    targets = [np.asarray(pair['output']) for pair in task['train']]
    if len(targets) < 2:
        return None
    grids = [np.asarray(pair['input']) for pair in task['train'] + task['test']]
    frames = {mode: [frame(grid, mode) for grid in grids] for mode in ('zero', 'dominant')}
    cards = {}
    for mode, code in product(frames, range(8)):
        cards[mode, code] = [paint(grid, layout, code) for grid, layout in zip(grids, frames[mode])]

    def matching(skip=None):
        return [card for card, results in cards.items()
                if all(np.array_equal(result, target)
                       for i, (result, target) in enumerate(zip(results, targets)) if i != skip)]

    fitted = matching()
    if not fitted:
        return None
    for i, target in enumerate(targets):
        if any(not np.array_equal(cards[card][i], target) for card in matching(skip=i)):
            return None

    predictions = []
    for card in fitted:
        results = cards[card][len(targets):]
        if any(grid is None for grid in results):
            return None
        predictions.append([grid.tolist() for grid in results])
    if any(result != predictions[0] for result in predictions):
        return None
    return {
        'family': 'affine lattice legend',
        'cards': [{'background': mode, 'orientation': code} for mode, code in fitted],
        'demonstrations': len(targets),
        'grids': predictions[0],
    }
