"""Evaluate blind tasks without passing IDs, family names or query answers to inference."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from random import Random
from time import perf_counter

from .predict import predict


def run_job(job):
    task, multi = job
    return predict(task, multi)


def varied_views(task, random):
    palette = [0] + random.sample(range(1, 10), 9)
    flip = random.choice((False, True))
    left, right = random.randrange(5), random.randrange(5)

    def convert(grid):
        if len(grid) != 1:
            raise ValueError('The varied-view benchmark expects one-row grids')
        pixels = grid[0][::-1] if flip else grid[0]
        return [[0] * left + [palette[color] for color in pixels] + [0] * right]

    return {split: [{name: convert(grid) for name, grid in pair.items() if name in ('input', 'output')}
                    for pair in task[split]] for split in ('train', 'test')}


def evaluate(paths, multi, workers, stress=False):
    answers = []
    jobs = []
    random = Random(449)
    for _, path in paths:
        task = json.loads(path.read_text())
        if stress:
            task = varied_views(task, random)
        answers.append([query['output'] for query in task['test']])
        jobs.append(({'train': task['train'], 'test': [{'input': query['input']}
                                                     for query in task['test']]}, multi))
    start = perf_counter()
    if workers == 1:
        predictions = list(map(run_job, jobs))
    else:
        with ProcessPoolExecutor(workers) as executor:
            predictions = list(executor.map(run_job, jobs, chunksize=4))
    seconds = round(perf_counter()-start, 3)
    counts = defaultdict(lambda: dict(tasks=0, pass1=0, pass2=0, pool=0, proposed=0))
    misses = []
    successful = []
    for (name, path), choices, expected in zip(paths, predictions, answers):
        guesses = [choice['grids'] for choice in choices]
        stats = counts[name]
        stats['tasks'] += 1
        stats['pass1'] += expected in guesses[:1]
        stats['pass2'] += expected in guesses[:2]
        stats['pool'] += expected in guesses
        stats['proposed'] += bool(guesses)
        if expected not in guesses[:1]:
            misses.append((name, path.name, len(guesses), expected in guesses))
        if expected in guesses[:1]:
            successful.append(path.stem)
    return dict(total={key: sum(stats[key] for stats in counts.values())
                       for key in ('tasks', 'pass1', 'pass2', 'pool', 'proposed')},
                families=counts, misses=misses, successes=successful, seconds=seconds,
                predictions_sha256=hashlib.sha256(json.dumps(predictions).encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks', type=Path)
    parser.add_argument('--single-parse', action='store_true')
    parser.add_argument('--paper-900', action='store_true', help='Use indices 0 through 49 in each 1D family')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--stress-views', action='store_true',
                        help='Apply a seeded palette permutation, reflection and padding per task')
    args = parser.parse_args()
    paths = [(file.parent.name, file) for file in sorted(args.tasks.rglob('*.json'))]
    if args.paper_900:
        paths = [(name, path) for name, path in paths if int(path.stem.rsplit('_', 1)[-1]) < 50]
        if len(paths) != 900:
            parser.error('Expected 900 benchmark tasks with indices 0 through 49')
    if not paths:
        parser.error('No benchmark tasks found')
    print(json.dumps(evaluate(paths, not args.single_parse, args.workers, args.stress_views), indent=2))
