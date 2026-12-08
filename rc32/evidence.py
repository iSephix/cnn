"""Summarize live failures with a small counterexample and shared palette evidence."""
from dataclasses import dataclass

import numpy as np

from .programs import PARSERS, shape_of


@dataclass(frozen=True)
class Evidence:
    features: np.ndarray
    shape_error: float
    pixel_error: float
    exact_shapes: bool


def ratio(a, b):
    return float(np.clip(np.log2(a/b) / 3, -1, 1))


def count(grid):
    return np.bincount(grid.ravel(), minlength=10)


def contrast(grid):
    h = np.mean(grid[1:] != grid[:-1]) if grid.shape[0] > 1 else 0
    w = np.mean(grid[:, 1:] != grid[:, :-1]) if grid.shape[1] > 1 else 0
    return h, w


def pairs(scenes, targets):
    return [(scene.grid, target) for scene, target in zip(scenes, targets)]


def counterexample(examples, table):
    """Report the smallest demonstrated mismatch after the best shared palette fit."""
    cases = []
    for grid, target in examples:
        h, w = grid.shape
        y, x = target.shape
        if grid.shape != target.shape:
            cases.append((abs(h-y) + abs(w-x), (ratio(y, h), ratio(x, w), 0, 0, 0, 0)))
            continue
        residual = table[grid] != target
        if residual.any():
            row, col = np.argwhere(residual)[0]
            cases.append((int(residual.sum()), (0, 0, 1, row/h, col/w, float(grid[row, col] != 0))))
    return min(cases, key=lambda x: x[0])[1] if cases else (0,)*6


def observe(scenes, targets):
    examples = pairs(scenes, targets)
    matching = [(grid, goal) for grid, goal in examples if grid.shape == goal.shape]
    counts = np.zeros((10, 10), dtype=int)
    for grid, target in matching:
        counts += np.bincount((grid*10+target).ravel(), minlength=100).reshape(10, 10)
    pixel_error = 1 - counts.max(axis=1).sum()/max(1, counts.sum()) if matching else 1.0
    all_shapes = len(matching) == len(examples)
    rows = []
    for grid, goal in examples:
        h, w = grid.shape
        y, x = goal.shape
        a, b = count(grid), count(goal)
        rows.append((ratio(y, h), ratio(x, w), ratio(y*x, h*w), h/30, w/30, y/30, x/30,
                     float((h, w) == (y, x)), float((h, w) == (x, y)),
                     float(h % 2 == 0), float(w % 2 == 0),
                     np.count_nonzero(a)/10, np.count_nonzero(b)/10,
                     a[0]/grid.size, b[0]/goal.size, *contrast(grid), *contrast(goal)))
    rows = np.asarray(rows, dtype=np.float32)
    shape_error = float(np.mean(np.abs(rows[:, :2])))
    token = scenes[0].parse
    types = ['grid', *('zero:'+p for p in PARSERS), *('dominant:'+p for p in PARSERS)]
    hint = counterexample(examples, counts.argmax(axis=1))
    features = np.concatenate((rows.mean(axis=0), rows.min(axis=0)[:3], rows.max(axis=0)[:3],
                               [pixel_error, shape_error], hint, [float(token == tag) for tag in types]))
    return Evidence(features.astype(np.float32), shape_error, float(pixel_error), all_shapes)


def output_shape_hint(scenes, targets, operation):
    estimates = [shape_of(scene.grid, operation) for scene in scenes[:len(targets)]]
    if any(size is None for size in estimates):
        return 0
    return 0.10 * (sum(tuple(size) == target.shape for size, target in zip(estimates, targets)) / len(targets))
