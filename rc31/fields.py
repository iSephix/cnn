"""Palette-relative fields shared by the linear and neural concept readouts."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import ndimage

from rc27.concepts import components

from .geometry import dominant


OFFSETS = [(r, c) for radius in (1, 2) for r, c in product((-radius, 0, radius), repeat=2)
           if r or c]


def shift(grid, row, col):
    height, width = grid.shape
    out = np.full_like(grid, -1)
    if abs(row) < height and abs(col) < width:
        out[max(0, -row):min(height, height-row), max(0, -col):min(width, width-col)] = grid[
            max(0, row):min(height, height+row), max(0, col):min(width, width+col)]
    return out


def relative_parts(grid, bg, separated):
    height, width = grid.shape
    fields = np.zeros((height, width, 14), dtype=np.float32)
    parts = components(grid, bg, separated=separated, diagonal=1)
    if not parts:
        return fields
    areas = [obj['area'] for obj in parts]
    for obj in parts:
        box, mask = obj['box'], obj['mask']
        h, w = mask.shape
        rows, cols = np.indices(mask.shape)
        interior = ndimage.binary_erosion(mask)
        values = (
            rows == 0, rows == h-1, cols == 0, cols == w-1,
            rows / max(1, h-1), cols / max(1, w-1),
            np.log2(obj['area']+1)/8, obj['area'] == max(areas), obj['area'] == min(areas),
            obj['area'] / (h*w), h == w, h > w, interior,
            np.any(ndimage.binary_fill_holes(mask) & ~mask),
        )
        target = fields[box]
        for index, value in enumerate(values):
            target[:, :, index][mask] = np.broadcast_to(value, mask.shape)[mask]
    return fields


def nearest_inks(grid, bg):
    """First non-background color strictly in each cardinal direction."""
    result = []
    for axis, backwards in product((0, 1), (False, True)):
        source = grid if axis == 1 else grid.T
        if backwards:
            source = source[:, ::-1]
        colors = np.full(source.shape, -1, dtype=np.int16)
        distances = np.zeros(source.shape, dtype=np.float32)
        last_color = np.full(len(source), -1, dtype=np.int16)
        last_index = np.full(len(source), -1, dtype=np.int16)
        for column, current in enumerate(source.T):
            colors[:, column] = last_color
            distances[:, column] = np.where(last_index >= 0, 1/(1+column-last_index), 0)
            last_color = np.where(current != bg, current, last_color)
            last_index = np.where(current != bg, column, last_index)
        if backwards:
            colors, distances = colors[:, ::-1], distances[:, ::-1]
        if axis == 0:
            colors, distances = colors.T, distances.T
        result.append((colors, distances))
    return result


def normalized_distance(mask):
    return ndimage.distance_transform_edt(~mask) / max(mask.shape) if mask.any() else np.ones(mask.shape)


@dataclass
class Frame:
    grid: np.ndarray
    colors: tuple
    fields: np.ndarray


def frame(grid, colors, bg_mode='zero', relational=True, guide=None, compact=False):
    """Build a shared color-conditioned feature vector for every cell."""
    grid = np.asarray(grid, dtype=np.int16)
    h, w = grid.shape
    bg = 0 if bg_mode == 'zero' else dominant(grid)
    rows, cols = np.indices(grid.shape)
    foreground = grid != bg
    near = nearest_inks(grid, bg) if relational and not compact else []
    neighbors = [shift(grid, r, c) for r, c in OFFSETS]
    masks = [(neighbor == grid) for neighbor in neighbors[:8]]
    common = [foreground, *[np.isin(neighbor, [color for color in colors if color != bg])
                            for neighbor in neighbors]] if compact else [
        foreground, rows == 0, rows == h-1, cols == 0, cols == w-1,
        rows / max(1, h-1), cols / max(1, w-1), *masks]
    if relational and not compact:
        filled = ndimage.binary_fill_holes(foreground)
        common.extend((filled, filled & ~foreground, ndimage.binary_erosion(foreground),
                       ndimage.distance_transform_cdt(np.pad(foreground, 1), metric='taxicab')[1:-1, 1:-1] / max(h, w),
                       *[distance for _, distance in near]))
        for spaced in (False, True):
            common.extend(np.moveaxis(relative_parts(grid, bg, spaced), -1, 0))
    ranked = np.bincount(grid.ravel(), minlength=10)
    arrays = []
    for color in colors:
        mask = grid == color
        r_has = mask.any(axis=1)
        c_has = mask.any(axis=0)
        features = [mask, color == bg, ranked[color] > 0]
        if not compact:
            features.extend((ranked[color] / grid.size, ranked[color] == ranked.max()))
        features.extend(neighbor == color for neighbor in neighbors)
        if relational and not compact:
            # Logical spans are local witnesses for line extension and enclosure.
            upper = np.maximum.accumulate(mask, axis=0)
            lower = np.maximum.accumulate(mask[::-1], axis=0)[::-1]
            left = np.maximum.accumulate(mask, axis=1)
            right = np.maximum.accumulate(mask[:, ::-1], axis=1)[:, ::-1]
            locations = np.argwhere(mask)
            if len(locations):
                lo, hi = locations.min(axis=0), locations.max(axis=0)
                in_box = (lo[0] <= rows) & (rows <= hi[0]) & (lo[1] <= cols) & (cols <= hi[1])
                on_box = in_box & ((lo[0] == rows) | (hi[0] == rows) | (lo[1] == cols) | (hi[1] == cols))
            else:
                in_box = on_box = np.zeros_like(mask)
            features.extend((r_has[:, None], c_has[None, :], upper & lower, left & right, in_box, on_box,
                             normalized_distance(mask), ndimage.binary_fill_holes(mask),
                             mask[::-1], mask[:, ::-1],
                             mask.sum(axis=1)[:, None] / w, mask.sum(axis=0)[None, :] / h,
                             *[ink == color for ink, _ in near],
                             *[np.where(ink == color, distance, 0) for ink, distance in near]))
        if guide is None:
            auxiliary = [False] * 8
        else:
            guide_mask = guide == color
            auxiliary = [True, guide_mask, guide != bg, guide == grid,
                         guide_mask.any(axis=1)[:, None], guide_mask.any(axis=0)[None, :],
                         guide_mask.any(), normalized_distance(guide_mask)]
        fields = common[:1] + features + common[1:] + auxiliary
        arrays.append(np.column_stack([np.broadcast_to(field, grid.shape).ravel() for field in fields]))
    data = np.ascontiguousarray(np.stack(arrays, axis=1), dtype=np.float32)
    # Column one is the palette-relative copy connection in the network.
    return Frame(grid, colors, data)


def role_table(examples):
    """Describe task-level color roles using only the supplied demonstrations."""
    total = len(examples)
    prior_in = [sum(np.any(before == color) for before, _ in examples) / total for color in range(10)]
    prior_out = [sum(np.any(after == color) for _, after in examples) / total for color in range(10)]
    new_colors = {color for color, (source, target) in enumerate(zip(prior_in, prior_out)) if not source and target}
    first_seen = {}
    for _, after in examples:
        for color in after.ravel().tolist():
            if color in new_colors and color not in first_seen:
                first_seen[color] = len(first_seen)
    return np.asarray([(src, dst, float(color in new_colors),
                        1/(1+first_seen[color]) if color in first_seen else 0)
                       for color, (src, dst) in enumerate(zip(prior_in, prior_out))], dtype=np.float32)


def embed_roles(source, table):
    roles = table[list(source.colors)]
    expanded = np.broadcast_to(roles, (*source.fields.shape[:2], roles.shape[-1]))
    return Frame(source.grid, source.colors, np.concatenate((source.fields, expanded), axis=-1))


def condition(frames, examples):
    table = role_table(examples)
    return [embed_roles(source, table) for source in frames]
