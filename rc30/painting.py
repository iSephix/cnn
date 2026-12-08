"""Infer exact paint programs over competing object and region interpretations."""
from collections import Counter
from itertools import product

import numpy as np
from scipy import ndimage

from rc27.concepts import background, components


CANVASES = ('same', 'crop')


def boxes(grid, bg, parser):
    if parser in ('four', 'eight', 'monochrome'):
        return components(grid, bg, separated=parser == 'monochrome',
                          diagonal=2 if parser == 'eight' else 1)
    result = []
    for color in np.unique(grid):
        if color == bg:
            continue
        coords = np.argwhere(grid == color)
        low, high = coords.min(axis=0), coords.max(axis=0)+1
        box = tuple(slice(a, b) for a, b in zip(low, high))
        mask = grid[box] == color
        result.append(dict(box=box, mask=mask, patch=np.where(mask, grid[box], bg),
                           area=int(mask.sum()), top=int(low[0]), left=int(low[1])))
    return result


def view(grid, bg, objects, region):
    if not objects or len(objects) > 48:
        return None
    footprints = []
    attrs = []
    used = np.zeros(grid.shape, dtype=np.int16)
    for obj in objects:
        patch, body, box = obj['patch'], obj['mask'], obj['box']
        hole = ndimage.binary_fill_holes(body) & ~body
        if region == 'body':
            mask = body
        elif region == 'box':
            mask = np.ones_like(body)
        elif region == 'holes':
            mask = hole
        else:
            mask = body & ~ndimage.binary_erosion(body, border_value=0)
        if not mask.any():
            continue
        np.add(used[box], mask, out=used[box])
        h, w = body.shape
        own = Counter(map(int, patch[body]))
        top, left = obj['top'], obj['left']
        attrs.append({
            'area': obj['area'], 'height': h, 'width': w, 'color': own.most_common(1)[0][0],
            'palette_size': len(own), 'parity': obj['area'] % 2, 'solid': bool(body.all()),
            'edge': (top == 0, left == 0, top+h == grid.shape[0], left+w == grid.shape[1]),
            'top': top, 'left': left, 'bottom': grid.shape[0]-top-h, 'right': grid.shape[1]-left-w,
            'holes': int(hole.sum()), 'orientation': int(h > w)-int(w > h),
            'size': (h, w), 'shape': (h, w, body.tobytes().hex()),
            'horizontal_symmetry': np.array_equal(body, body[::-1]),
            'vertical_symmetry': np.array_equal(body, body[:, ::-1]),
        })
        footprints.append((box, mask))
    if not attrs or (used > 1).any():
        return None
    for name in ('area', 'height', 'width', 'top', 'left', 'bottom', 'right'):
        ranks = sorted({row[name] for row in attrs})
        for row in attrs:
            row[name + '_min'] = row[name] == ranks[0]
            row[name + '_max'] = row[name] == ranks[-1]
    shapes = Counter(row['shape'] for row in attrs)
    colors = Counter(row['color'] for row in attrs)
    for row in attrs:
        row['unique_shape'] = shapes[row['shape']] == 1
        row['unique_color'] = colors[row['color']] == 1
        row['same_width_and_height'] = row['height'] == row['width']
    return footprints, attrs, used != 0, bg


def action_options(before, after, row, bg):
    options = set()
    if np.array_equal(before, after):
        options.add('keep')
    if np.all(after == after[0]):
        color = int(after[0])
        options.add(color)
        if color == bg:
            options.add('background')
        if color == row['color']:
            options.add('object_color')
    return options


def palette_per_field(observations, name):
    choices = {}
    for attrs, options in observations:
        value = attrs[name] if name else None
        choices[value] = choices.get(value, options) & options
        if not choices[value]:
            return None
    return {key: next(action for action in ('keep', 'background', 'object_color', *range(10))
                      if action in options) for key, options in choices.items()}


def crop(grid, bg):
    coordinates = np.argwhere(grid != bg)
    if not len(coordinates):
        return None
    low, high = coordinates.min(axis=0), coordinates.max(axis=0)+1
    return grid[low[0]:high[0], low[1]:high[1]]


def targets_in_frame(inputs, targets, canvas, bgs):
    if canvas == 'same':
        return targets if all(x.shape == y.shape for x, y in zip(inputs, targets)) else None
    padded = []
    for grid, target, bg in zip(inputs, targets, bgs):
        content = crop(grid, bg)
        if content is None or content.shape != target.shape:
            return None
        row, col = np.argwhere(grid != bg).min(axis=0)
        framed = np.full_like(grid, bg)
        framed[row:row+target.shape[0], col:col+target.shape[1]] = target
        padded.append(framed)
    return padded


def render(grid, frame, canvas, field, palette):
    footprints, rows, _, bg = frame
    output = grid.copy()
    for (box, mask), row in zip(footprints, rows):
        key = row[field] if field else None
        if key not in palette:
            return None
        action = palette[key]
        if action == 'background':
            output[box][mask] = bg
        elif action == 'object_color':
            output[box][mask] = row['color']
        elif action != 'keep':
            output[box][mask] = action
    return crop(output, bg) if canvas == 'crop' else output


def solve(train, queries, multi=True):
    inputs, targets = map(list, zip(*[(np.asarray(x), np.asarray(y)) for x, y in train]))
    queries = [np.asarray(query) for query in queries]
    if any(y.size > x.size for x, y in zip(inputs, targets)):
        return {}
    if all(np.array_equal(x, y) for x, y in zip(inputs, targets)):
        return {}
    parsers = ('four', 'eight', 'monochrome', 'palette') if multi else ('monochrome',)
    grouped = {}
    for bg_mode in ('zero', 'dominant'):
        bgs = [background(grid, bg_mode) for grid in inputs + queries]
        shapes = {canvas: targets_in_frame(inputs, targets, canvas, bgs) for canvas in CANVASES}
        for parser in parsers:
            objects = [boxes(grid, bg, parser) for grid, bg in zip(inputs + queries, bgs)]
            for region in ('body', 'box', 'holes', 'boundary'):
                frames = [view(grid, bg, parts, region)
                          for grid, bg, parts in zip(inputs + queries, bgs, objects)]
                if any(frame is None for frame in frames):
                    continue
                observations_by_canvas = {}
                for canvas, goal in shapes.items():
                    if goal is None:
                        continue
                    observations = []
                    for before, after, (footprints, attrs, coverage, bg) in zip(inputs, goal, frames):
                        if not np.array_equal(before[~coverage], after[~coverage]):
                            break
                        for (box, mask), row in zip(footprints, attrs):
                            observations.append((row, action_options(before[box][mask], after[box][mask], row, bg)))
                    else:
                        if observations and all(options for _, options in observations):
                            observations_by_canvas[canvas] = observations
                for canvas, observations in observations_by_canvas.items():
                    for field in (None, *observations[0][0]):
                        palette = palette_per_field(observations, field)
                        if palette is None:
                            continue
                        rendered = [render(grid, frame, canvas, field, palette)
                                    for grid, frame in zip(inputs + queries, frames)]
                        if any(grid is None for grid in rendered):
                            continue
                        if any(not np.array_equal(grid, goal) for grid, goal in zip(rendered, targets)):
                            continue
                        cost = 4 + len(palette) + int(field is not None) + int(region != 'body') + int(canvas != 'same')
                        key = tuple(tuple(map(tuple, output.tolist())) for output in rendered[len(inputs):])
                        if key not in grouped or cost < grouped[key][0]:
                            grouped[key] = cost, dict(objects=parser, paint_region=region, background=bg_mode,
                                                      canvas=canvas, field=field, actions=list(palette.items()))
    return grouped
