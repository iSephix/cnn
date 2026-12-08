"""Typed scene edits and executable ARC transformation cards."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import ndimage

from rc26.programs import recolor, valid
from rc27.concepts import components, orient


PARSERS = {
    'mono': (True, 1),
    'mixed': (False, 1),
    'diagonal': (False, 2),
}


@dataclass(frozen=True)
class Scene:
    grid: np.ndarray
    parse: str = 'grid'


def bg_of(grid, mode='zero'):
    if mode == 'zero':
        return 0
    return int(np.bincount(grid.ravel(), minlength=10).argmax())


def crop(grid, mask):
    points = np.argwhere(mask)
    if not len(points):
        return None
    low, high = points.min(axis=0), points.max(axis=0)+1
    return grid[low[0]:high[0], low[1]:high[1]]


def shape_of(grid, operation):
    name, *args = operation
    h, w = grid.shape
    if name == 'orient':
        return (w, h) if args[0] % 2 else (h, w)
    if name in ('tile', 'scale'):
        return h*args[0], w*args[0]
    if name == 'mirror':
        if args[0] == 0:
            return 2*h, w
        return h, 2*w
    if name == 'panels':
        if args[0] == 0:
            return (h-args[1])//2, w
        return h, (w-args[1])//2
    if name in ('parse', 'retain', 'holes', 'outline', 'bridge', 'reverse_colors'):
        return h, w
    return None


def panel(grid, axis, gap, kind):
    extent = grid.shape[axis]-gap
    if extent < 2 or extent % 2:
        return None
    left, right = np.split(grid.swapaxes(0, axis), [extent//2])[:2]
    right = right[gap:]
    if kind == 'first':
        out = left
    elif kind == 'second':
        out = right
    else:
        a, b = left != 0, right != 0
        mask = {'or': a | b, 'and': a & b, 'xor': a ^ b, 'difference': a & ~b}[kind]
        out = np.where(mask, np.where(a, left, right), 0)
    return out.swapaxes(0, axis)


def build_parts(scene):
    mode, parse = scene.parse.split(':')
    bg = bg_of(scene.grid, mode)
    separated, diagonal = PARSERS[parse]
    return bg, components(scene.grid, bg, separated, diagonal)


def pick(parts, by):
    if not parts:
        return None
    if by == 'largest':
        metric = lambda part: -part['area']
    elif by == 'smallest':
        metric = lambda part: part['area']
    elif by == 'richest':
        metric = lambda part: -len(np.unique(part['patch'][part['mask']]))
    else:
        metric = lambda part: (part['top'], part['left'])
    ordered = sorted(parts, key=metric)
    return ordered[0] if len(ordered) == 1 or metric(ordered[0]) != metric(ordered[1]) else None


def edit(scene, operation):
    name, *args = operation
    grid, parse = scene.grid, scene.parse
    predicted = shape_of(grid, operation)
    if predicted is not None and (min(predicted) < 1 or max(predicted) > 30):
        return None
    if name == 'parse':
        return Scene(grid, args[0])
    if name == 'orient':
        return Scene(orient(grid, args[0]))
    if name == 'crop':
        result = crop(grid, grid != bg_of(grid, args[0]))
    elif name == 'color':
        result = crop(grid, grid == args[0])
    elif name == 'panels':
        result = panel(grid, *args)
    elif name == 'tile':
        result = np.tile(grid, (args[0], args[0]))
    elif name == 'scale':
        result = grid.repeat(args[0], axis=0).repeat(args[0], axis=1)
    elif name == 'mirror':
        result = np.concatenate((grid, np.flip(grid, axis=args[0])), axis=args[0])
    elif name == 'compress':
        result = grid[np.r_[True, np.any(grid[1:] != grid[:-1], axis=1)]]
        result = result[:, np.r_[True, np.any(result[:, 1:] != result[:, :-1], axis=0)]]
    elif name == 'bridge':
        result = grid.copy()
        for row in result.swapaxes(0, args[0]):
            for color in np.unique(row):
                if color:
                    indices = np.flatnonzero(row == color)
                    start, stop = indices[0], indices[-1]+1
                    region = row[start:stop]
                    region[region == 0] = color
    elif name == 'reverse_colors':
        colors = np.unique(grid)
        colors = colors[colors != 0]
        table = np.arange(10)
        table[colors] = colors[::-1]
        result = table[grid]
    elif parse != 'grid':
        bg, parts = build_parts(scene)
        if name in ('take', 'retain'):
            part = pick(parts, args[0])
            if part is None:
                return None
            if name == 'take':
                result = part['patch']
            else:
                result = np.full_like(grid, bg)
                result[part['box']] = part['patch']
        elif name in ('holes', 'outline'):
            result = grid.copy()
            for part in parts:
                ink = int(np.bincount(part['patch'][part['mask']]).argmax())
                region = result[part['box']]
                if name == 'holes':
                    mask = ndimage.binary_fill_holes(part['mask']) & (region == bg)
                    region[mask] = ink
                elif name == 'outline':
                    region[ndimage.binary_erosion(part['mask'])] = bg
        else:
            return None
    else:
        return None
    return Scene(result.astype(np.int16, copy=False)) if result is not None and valid(result) else None


GRID_OPERATIONS = (
    *(('parse', mode+':'+name) for mode, name in product(('zero', 'dominant'), PARSERS)),
    *(('crop', name) for name in ('zero', 'dominant')),
    *(('color', code) for code in range(10)),
    *(('orient', code) for code in range(1, 8)),
    *(('panels', axis, gap, style) for axis, gap, style in
      product(range(2), range(2), ('first', 'second', 'or', 'and', 'xor', 'difference'))),
    *(('tile', factor) for factor in (2, 3)),
    *(('scale', factor) for factor in (2, 3)),
    *(('mirror', axis) for axis in (0, 1)),
    ('compress',),
    ('bridge', 0),
    ('bridge', 1),
    ('reverse_colors',),
)
SCENE_OPERATIONS = (
    *((name, rank) for name, rank in product(('take', 'retain'), ('largest', 'smallest', 'richest', 'first'))),
    ('holes',), ('outline',),
)
OPERATIONS = GRID_OPERATIONS + SCENE_OPERATIONS
INDEX = {op: i for i, op in enumerate(OPERATIONS)}


def can_apply(operation, scenes):
    if operation in SCENE_OPERATIONS and scenes[0].parse == 'grid':
        return False
    if operation[0] == 'parse' and scenes[0].parse != 'grid':
        return False
    if operation[0] == 'color' and any(not np.any(scene.grid == operation[1]) for scene in scenes):
        return False
    if operation[0] == 'panels':
        axis, gap, _ = operation[1:]
        if any((scene.grid.shape[axis]-gap) % 2 or scene.grid.shape[axis]-gap < 2 for scene in scenes):
            return False
    estimates = [shape_of(scene.grid, operation) for scene in scenes]
    return all(size is None or (0 < min(size) and max(size) <= 30) for size in estimates)


def run(grid, steps, palette=None):
    state = Scene(np.asarray(grid, dtype=np.int16))
    for step in steps:
        state = edit(state, tuple(step))
        if state is None:
            return None
    return state.grid if palette is None else np.asarray(palette)[state.grid]


def bind_colors(scenes, targets):
    return recolor([scene.grid for scene in scenes], targets)


def make_task(task):
    if not task['train'] or not task['test'] or any('output' in row for row in task['test']):
        raise ValueError('Expected demonstrations and unlabeled query grids')
    train = tuple(np.asarray(row['input'], dtype=np.int16) for row in task['train'])
    targets = tuple(np.asarray(row['output'], dtype=np.int16) for row in task['train'])
    tests = tuple(np.asarray(row['input'], dtype=np.int16) for row in task['test'])
    if any(not valid(grid) for grid in train+targets+tests):
        raise ValueError('Unsupported grid dimensions or palette')
    return tuple(Scene(grid) for grid in train+tests), targets
