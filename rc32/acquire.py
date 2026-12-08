"""Acquire reusable, parameterized subprograms from exact source programs."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product

from .programs import INDEX, OPERATIONS


@dataclass(frozen=True)
class Card:
    pattern: tuple
    # Position-specific domains are constrained to the executable grammar.
    domains: tuple
    support: int

    def instantiate(self, scores, limit=3):
        options = [sorted(domain, key=lambda operation: -scores[INDEX[operation]])[:2]
                   for domain in self.domains]
        paths = sorted(product(*options), key=lambda path: -sum(scores[INDEX[op]] for op in path))
        return paths[:limit]

    def encode(self):
        return {'pattern': list(self.pattern), 'domains': self.domains, 'support': self.support}

    @classmethod
    def read(cls, record):
        return cls(tuple(record['pattern']),
                   tuple(tuple(tuple(op) for op in options) for options in record['domains']),
                   record['support'])


def acquire(solutions, maximum=24):
    """Anti-unify fragments with the same operator sequence over independent tasks."""
    votes = Counter()
    witnesses = defaultdict(list)
    task_votes = defaultdict(set)
    for task, path in solutions:
        used = task_votes[task]
        for length in (2, 3):
            for start in range(len(path)-length+1):
                fragment = tuple(path[start:start+length])
                key = tuple(op[0] for op in fragment)
                if key not in used:
                    votes[key] += 1
                    used.add(key)
                witnesses[key].append(fragment)
    cards = []
    for pattern, support in votes.most_common():
        if support < 3:
            continue
        choices = []
        for position, name in enumerate(pattern):
            observed = {path[position] for path in witnesses[pattern]}
            if len(observed) > 1:
                observed = {op for op in OPERATIONS if op[0] == name}
            choices.append(tuple(sorted(observed, key=INDEX.get)))
        cards.append(Card(pattern, tuple(choices), support))
    cards.sort(key=lambda card: (-(len(card.pattern)-1)*card.support, card.pattern))
    return tuple(cards[:maximum])
