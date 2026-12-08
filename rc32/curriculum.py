"""Generate family-separated demonstrations for program-policy training."""
from random import Random

import numpy as np

from .programs import run


SOURCE_FAMILIES = (
    'object_turn_scale', 'object_turn_tile', 'panel_turn', 'panel_scale',
    'scene_outline', 'frame_holes', 'crop_turn', 'bridge_mirror',
    'raw_turn_mirror', 'raw_turn_tile',
)
VALIDATION_FAMILIES = ('object_turn', 'panel_turn_mirror', 'frame_holes_tile')
HOLDOUT_FAMILIES = ('object_turn_mirror', 'panel_turn_tile', 'frame_holes_turn',
                    'object_outline_scale', 'bridge_turn_tile', 'crop_mirror_turn')


def path_for(name, rng):
    turn = ('orient', rng.randrange(1, 8))
    scaling = ('scale', rng.choice((2, 3)))
    tiling = ('tile', rng.choice((2, 3)))
    mirror = ('mirror', rng.randrange(2))
    parser = ('parse', 'zero:'+rng.choice(('mono', 'mixed', 'diagonal')))
    object_ = (parser, ('take', rng.choice(('largest', 'smallest', 'richest'))))
    panels = ('panels', rng.randrange(2), rng.randrange(2),
              rng.choice(('or', 'xor', 'and', 'difference', 'first', 'second')))
    outline = (parser, ('outline',))
    holes = (('parse', 'zero:mixed'), ('holes',))
    crop = ('crop', rng.choice(('zero', 'dominant')))
    bridge = ('bridge', rng.randrange(2))
    variants = {
        'object_turn_scale': (*object_, turn, scaling),
        'object_turn_tile': (*object_, turn, tiling),
        'panel_turn': (panels, turn),
        'panel_scale': (panels, scaling),
        'scene_outline': (*outline, turn),
        'frame_holes': (*holes, mirror),
        'crop_turn': (crop, turn),
        'bridge_mirror': (bridge, mirror),
        'raw_turn_mirror': (turn, mirror),
        'raw_turn_tile': (turn, tiling),
        'object_turn': (*object_, turn),
        'panel_turn_mirror': (panels, turn, mirror),
        'frame_holes_tile': (*holes, tiling),
        'object_turn_mirror': (*object_, turn, mirror),
        'panel_turn_tile': (panels, turn, tiling),
        'frame_holes_turn': (*holes, turn, mirror),
        'object_outline_scale': (*outline, scaling),
        'bridge_turn_tile': (bridge, turn, tiling),
        'crop_mirror_turn': (crop, mirror, turn),
    }
    return variants[name]


def color_block(rng, size, colors):
    h, w = size
    values = np.asarray([[rng.choice(colors) for _ in range(w)] for _ in range(h)], dtype=np.int16)
    if np.count_nonzero(values) == 0:
        values[0, 0] = colors[-1]
    return values


def scene(name, path, rng, novel=False):
    colors = tuple(rng.sample(range(1, 10), 3))
    if name.startswith('panel'):
        _, axis, gap, _ = path[0]
        h, w = rng.randint(2+novel, 4+novel), rng.randint(3, 5+novel)
        left = color_block(rng, (h, w), (0, 0, *colors[:2]))
        right = color_block(rng, (h, w), (0, 0, *colors[1:]))
        line = np.full((1, w) if axis == 0 else (h, 1), colors[0], dtype=np.int16)
        return np.concatenate((left, line, right) if gap else (left, right), axis=axis)
    if name.startswith('frame'):
        h, w = rng.randint(3, 5+novel), rng.randint(4, 6+novel)
        grid = np.zeros((h+2, w+2), dtype=np.int16)
        grid[1:h+1, 1:w+1] = colors[0]
        grid[2:h, 2:w] = 0
        grid[-1, -1] = colors[1]
        return grid
    if name.startswith('object') or name.startswith('scene'):
        grid = np.zeros((9+novel, 9+novel), dtype=np.int16)
        shape = np.asarray(((1, 1, 1, 0), (1, 0, 1, 0), (1, 1, 1, 1)), dtype=np.int16)
        shape[1, 1] = int(rng.random() > .5)
        for x, y, patch in ((1, 1, colors[0]*shape), (6, 5, np.full((2, 2), colors[1])),
                            (4, 7, np.full((1, 1), colors[2]))):
            grid[x:x+patch.shape[0], y:y+patch.shape[1]] = patch
        return np.rot90(grid, rng.randrange(4))
    if name.startswith('bridge'):
        grid = np.zeros((rng.randint(3, 5+novel), rng.randint(3, 6+novel)), dtype=np.int16)
        work = grid if path[0][1] == 0 else grid.T
        for line in work:
            i, j = sorted(rng.sample(range(len(line)), 2))
            line[i] = line[j] = rng.choice(colors)
        return grid
    block = color_block(rng, (rng.randint(2, 5+novel), rng.randint(2, 6+novel)), (0, 0, *colors))
    if name.startswith('crop'):
        return np.pad(block, ((rng.randint(1, 2), rng.randint(0, 2)), (1, 1)))
    return block


def episode(name, rng, novel=False):
    for _ in range(70):
        path = path_for(name, rng)
        pairs = []
        for _ in range(100):
            source = scene(name, path, rng, novel and len(pairs) == 4)
            goal = run(source, path)
            if goal is None or not np.any(goal) or np.array_equal(source, goal):
                continue
            pairs.append({'input': source.tolist(), 'output': goal.tolist()})
            if len(pairs) == 5:
                return {'train': pairs[:4], 'test': [{'input': pairs[-1]['input']}]}, [pairs[-1]['output']], path
    raise RuntimeError(f'Could not generate executable examples for {name}')


def dataset(families, n, seed, novel=False):
    rng = Random(seed)
    return [(f'{family}-{index:03d}', family, *episode(family, rng, novel))
            for family in families for index in range(n)]
