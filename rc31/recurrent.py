"""Learn a synchronous neural update rule and roll it out over the grid."""
import numpy as np
from scipy import ndimage

from .fields import condition, frame
from .geometry import dominant
from .network import fit


NEIGHBORHOOD = ndimage.generate_binary_structure(2, 1)


def trace(before, after, bg):
    """Derive valid teacher steps for monotone, seeded color propagation."""
    changed = before != after
    if np.any(before[changed] != bg):
        return None
    state = before.copy()
    colors = np.unique(after[changed])
    transitions = []
    while np.any(state != after):
        updated = state.copy()
        for color in colors:
            reached = ndimage.binary_dilation(state == color, structure=NEIGHBORHOOD)
            updated[reached & (after == color) & (state == bg)] = color
        if np.array_equal(updated, state):
            return None
        transitions.append((state, updated))
        state = updated
    transitions.append((state, state))
    if len(transitions) > 9:
        positions = np.linspace(0, len(transitions)-1, 9, dtype=int)
        transitions = [transitions[index] for index in positions]
    return transitions


def step_frame(current, source, colors, bg_mode):
    return frame(current, colors, bg_mode, relational=True, guide=source)


def admission(state, colors, bg):
    """Only original paint and adjacent sources can win the per-cell competition."""
    empty = state == bg
    return np.column_stack([(state == color).ravel() | (
        empty & ndimage.binary_dilation(state == color, structure=NEIGHBORHOOD)).ravel()
        for color in colors])


def rollout(model, grid, bg, colors, mode, pairs):
    """Keep the original seeds and commit each newly painted pixel only once."""
    current = grid.copy()
    for _ in range(grid.size + 1):
        inputs = condition([step_frame(current, grid, colors, mode)], pairs)
        updated = model.predict(inputs[0], admission(current, colors, bg))
        if np.array_equal(updated, current):
            return current
        current = updated
    return current


def fit_rule(pairs, colors, mode, iterations, initial):
    inputs, labels, masks = [], [], []
    for before, after in pairs:
        bg = 0 if mode == 'zero' else dominant(before)
        steps = trace(before, after, bg)
        if steps is None:
            return None
        for state, target in steps:
            inputs.append(step_frame(state, before, colors, mode))
            labels.append(target)
            masks.append(admission(state, colors, bg))
    return fit(condition(inputs, pairs), labels, 20, iterations=iterations, limit=1300,
               initial=initial, masks=masks)


def score(model, pairs, mode, colors, support):
    for before, after in pairs:
        bg = 0 if mode == 'zero' else dominant(before)
        if not np.array_equal(rollout(model, before, bg, colors, mode, support), after):
            return False
    return True


def vocabulary(grids):
    return tuple(dict.fromkeys(color for grid in grids for color in grid.ravel().tolist()))


def solve(train, after, queries, mode, iterations, folds, initial=None):
    if any(x.shape != y.shape for x, y in zip(train, after)):
        return None
    colors = vocabulary(train + after + queries)
    pairs = list(zip(train, after))
    model = fit_rule(pairs, colors, mode, iterations, initial)
    if model is None or not score(model, pairs, mode, colors, pairs):
        return None
    output = [rollout(model, grid, 0 if mode == 'zero' else dominant(grid),
                      colors, mode, pairs).tolist() for grid in queries]
    passed = 0
    if folds:
        for index, (before, after) in enumerate(pairs):
            others = pairs[:index]+pairs[index+1:]
            fold_colors = vocabulary([frame for pair in others for frame in pair] + [before])
            verifier = fit_rule(others, fold_colors, mode, iterations, initial)
            if verifier is not None and score(verifier, [*others, (before, after)], mode, fold_colors, others):
                passed += 1
    return {'grids': output, 'folds': passed, 'demonstrations': len(train), 'background': mode,
            'view': {'kind': 'recurrent', 'parameter': ()}, 'relational': True,
            'hidden': model.hidden, 'weights': len(model.weights), 'iterations': model.iterations}
