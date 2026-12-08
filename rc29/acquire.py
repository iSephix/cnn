"""Induce executable relations between typed parameters in exact solution traces."""
from collections import Counter
from dataclasses import dataclass


def compose(left, right):
    """Compose square orientations in the same encoding as the grid transforms."""
    rotation = (left % 4 + (-1 if left >= 4 else 1) * (right % 4)) % 4
    return rotation + 4 * ((left >= 4) ^ (right >= 4))


def inverse(code):
    return code if code >= 4 else -code % 4


@dataclass(frozen=True)
class Card:
    stage: str
    scale: int
    offset: int
    support: int
    observations: int

    def __post_init__(self):
        if self.stage == 'template':
            valid = self.scale == 1 and 0 <= self.offset < 8
        elif self.stage == 'shift':
            valid = self.scale in (-1, 1)
        else:
            valid = False
        if not valid:
            raise ValueError('Invalid transform relation')
        if not 0 < self.support <= self.observations:
            raise ValueError('Invalid acquisition support')

    def matches(self, values):
        if self.stage == 'template':
            return compose(self.offset, values.origin_turn) == values.shape_turn
        return self.scale * values[0] + self.offset == values[1]


def relations(program):
    """Recover the relative transform and the two candidate linear shift relations."""
    relative = compose(program.spec.shape_turn, inverse(program.spec.origin_turn))
    row, col = program.shift
    return {('template', 1, relative), ('shift', 1, col - row), ('shift', -1, col + row)}


def acquire(results):
    """A task votes for a relation only when every exact explanation implies it."""
    solutions = [result.programs for result in results if result.complete and result.programs]
    votes = Counter()
    for programs in solutions:
        certain = set.intersection(*(relations(program) for program in programs))
        votes.update(certain)
    return tuple(Card(stage, scale, offset, support, len(solutions))
                 for (stage, scale, offset), support in sorted(votes.items())
                 if support >= 3 and 5 * support >= 4 * len(solutions))


def main():
    import argparse
    from dataclasses import asdict
    import json
    from pathlib import Path

    from .search import Problem, search

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks', type=Path, help='Directory of acquisition tasks')
    parser.add_argument('model', type=Path)
    parser.add_argument('--budget', type=int, default=6000)
    args = parser.parse_args()
    paths = sorted(args.tasks.glob('*.json'))
    if not paths:
        parser.error('No acquisition tasks found')
    results = [search(Problem(json.loads(path.read_text())['train']), budget=args.budget) for path in paths]
    cards = acquire(results)
    args.model.write_text(json.dumps([asdict(card) for card in cards], indent=2) + '\n')


if __name__ == '__main__':
    main()
