"""Reconstruct erased cells from exact translation classes in two dimensions."""
from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Lattice:
    height: int
    width: int
    shear: int

    @property
    def area(self):
        return self.height * self.width

    def classes(self, shape):
        """Residues modulo the translations (height, shear) and (0, width)."""
        row, column = np.ogrid[:shape[0], :shape[1]]
        return (row % self.height) * self.width + (column - row // self.height * self.shear) % self.width


LATTICES = sorted(
    (Lattice(height, width, shear)
     for height, width in product(range(1, 13), repeat=2)
     if height * width <= 64
     for shear in range(width)),
    key=lambda lattice: lattice.area,
)


def reconstruct(grid, erased, lattice):
    """Return a board only if every erasure has known, consistent evidence."""
    missing = grid == erased
    if not missing.any():
        return None
    classes = lattice.classes(grid.shape)
    known_classes, known_values = classes[~missing], grid[~missing]
    low = np.full(lattice.area, 10)
    high = np.full(lattice.area, -1)
    np.minimum.at(low, known_classes, known_values)
    np.maximum.at(high, known_classes, known_values)
    if np.any((high >= 0) & (low != high)):
        return None
    recovered = high[classes[missing]]
    if np.any(recovered < 0):
        return None
    result = grid.copy()
    result[missing] = recovered
    return result


def periodic(grid, lattice):
    """Test the two generating translations on the visible target."""
    height, width, shear = lattice.height, lattice.width, lattice.shear
    h, w = grid.shape
    if height >= h or width > w:
        return False
    if not np.array_equal(grid[:, width:], grid[:, :w - width]):
        return False
    return shear >= w or np.array_equal(grid[height:, shear:], grid[:h - height, :w - shear])


def fit_cards(examples, rectangular=False):
    """Keep the smallest supported lattices across all demonstrations."""
    erased = None
    for grid, target in examples:
        if grid.shape != target.shape or not np.any(grid != target):
            return []
        colors = np.unique(grid[grid != target])
        if len(colors) != 1 or (erased is not None and colors[0] != erased):
            return []
        erased = int(colors[0])

    matches = []
    for lattice in LATTICES:
        if matches and lattice.area > matches[0][1].area:
            break
        if rectangular and lattice.shear:
            continue
        if all(periodic(target, lattice)
               and np.array_equal(reconstruct(grid, erased, lattice), target)
               for grid, target in examples):
            matches.append((erased, lattice))
    return matches


def agree(cards, grids):
    if not cards:
        return None
    possibilities = []
    for erased, lattice in cards:
        results = [reconstruct(grid, erased, lattice) for grid in grids]
        if any(result is None for result in results):
            return None
        possibilities.append([result.tolist() for result in results])
    first = possibilities[0]
    return first if all(prediction == first for prediction in possibilities) else None


def predict(task, rectangular=False):
    if not task['train'] or not task['test'] or any('output' in query for query in task['test']):
        raise ValueError('Expected demonstrations and unlabeled queries')
    examples = [(np.asarray(pair['input']), np.asarray(pair['output'])) for pair in task['train']]
    if len(examples) < 2:
        return None
    cards = fit_cards(examples, rectangular)
    if not cards:
        return None
    grids = [np.asarray(query['input']) for query in task['test']]
    predictions = agree(cards, grids)
    if predictions is None:
        return None
    for i, (grid, target) in enumerate(examples):
        heldout = fit_cards(examples[:i] + examples[i + 1:], rectangular)
        if agree(heldout, [grid]) != [target.tolist()]:
            return None
    return {
        'family': 'translation lattice',
        'cards': [{'erasure_color': erased, 'translations': [
            [lattice.height, lattice.shear], [0, lattice.width]
        ]} for erased, lattice in cards],
        'demonstrations': len(examples),
        'grids': predictions,
    }
