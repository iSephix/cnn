"""Score frozen blind predictions and evaluate neural propagation transfer."""
import argparse
from collections import deque
import json
from pathlib import Path
from random import Random

import numpy as np
from threadpoolctl import threadpool_limits

from rc28.predict import read

from .predict import predict, verified


def score(labels, predictions, exclude=()):
    rows = read(predictions)
    hits, vetted, rejected, evaluated = [], [], [], []
    for path in sorted(labels.glob('*.json')):
        if path.stem in exclude:
            continue
        target = [pair['output'] for pair in read(path)['test']]
        proposals = rows[path.stem]
        evaluated.append(bool(proposals))
        if any(row['grids'] == target for row in proposals):
            hits.append(path.stem)
        decision = verified(proposals)
        if decision:
            (vetted if decision['grids'] == target else rejected).append(path.stem)
    return dict(tasks=len(evaluated), candidates=sum(evaluated), exact_query_hits=hits,
                verified_query_hits=vetted, verified_query_misses=rejected)


def corridor(length, lanes, hue=2, wall=8, rotation=0):
    """Generate an independent BFS target on a corridor with an unseeded lane."""
    grid = np.full((2*lanes+3, length+3), wall, dtype=np.int16)
    for index in range(lanes):
        row = 1+2*index
        grid[row, 1:length+1] = 0
        if index+1 < lanes:
            grid[row+1, length if index % 2 == 0 else 1] = 0
    grid[-2, 1:length+1] = 0
    grid[1, 1] = hue
    target = grid.copy()
    frontier = deque(((1, 1),))
    while frontier:
        row, col = frontier.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            y, x = row+dr, col+dc
            if target[y, x] == 0:
                target[y, x] = hue
                frontier.append((y, x))
    return {'input': np.rot90(grid, rotation).tolist(), 'output': np.rot90(target, rotation).tolist()}


def transfer(count=10, iterations=65, stress=False):
    successes = {mode: dict(pool=0, verified=0) for mode in ('linear', 'nonlinear', 'recurrent')}
    seeds = Random(397)
    for index in range(count):
        demos = [corridor(5+j, 2+j % 2, rotation=2*(j % 2)) for j in range(4)]
        test = corridor(6+index, 5 if not stress else 7,
                        hue=seeds.choice((3, 5, 6)) if stress else 2,
                        wall=seeds.choice((4, 7, 9)) if stress else 8,
                        rotation=1+2*(index % 2) if stress else 2*(index % 2))
        task = {'train': demos, 'test': [{'input': test['input']}]}
        for mode, counts in successes.items():
            candidates = predict(task, mode, iterations)
            correct = [test['output']]
            counts['pool'] += any(row['grids'] == correct for row in candidates)
            decision = verified(candidates)
            counts['verified'] += decision is not None and decision['grids'] == correct
    return {'tasks': count, 'stress': stress, 'results': successes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    corpus = modes.add_parser('score')
    corpus.add_argument('labels', type=Path)
    corpus.add_argument('predictions', type=Path)
    corpus.add_argument('--exclude-initial', type=Path)
    controlled = modes.add_parser('corridors')
    controlled.add_argument('--stress', action='store_true')
    controlled.add_argument('--tasks', type=int, default=10)
    args = parser.parse_args()
    if args.mode == 'score':
        excludes = set(read(args.exclude_initial)['training_ids']) if args.exclude_initial else ()
        result = score(args.labels, args.predictions, excludes)
    else:
        with threadpool_limits(limits=1):
            result = transfer(args.tasks, stress=args.stress)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
