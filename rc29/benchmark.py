"""Family holdout for acquiring search constraints from solved object programs."""
from dataclasses import asdict
import argparse
import json
from pathlib import Path
from random import Random
from time import process_time

import numpy as np

from .acquire import acquire
from .search import Problem, predictions, search


ACQUISITION = ('canvas_rotation', 'canvas_reflection', 'content_rotation')
HOLDOUT = ('pivot_rotation', 'pivot_copy', 'independent_orientation')
SHAPES = (
    ((0, 0), (1, 0), (2, 0), (2, 1)),
    ((0, 0), (1, 0), (1, 1), (2, 1), (2, 2)),
    ((0, 0), (0, 1), (1, 0)),
)


def transform(points, code):
    """Generate targets with matrix multiplication."""
    matrix = (
        ((1, 0), (0, 1)), ((0, -1), (1, 0)), ((-1, 0), (0, -1)), ((0, 1), (-1, 0)),
    )[code % 4]
    reflection = np.diag((1, -1)) if code >= 4 else np.eye(2, dtype=int)
    return points @ (np.array(matrix) @ reflection).T


def example(random, family, origin_turn, shape_turn, shift, color):
    anchored = family.startswith('pivot') or family == 'independent_orientation'
    copy = family == 'pivot_copy'
    for _ in range(400):
        h, w = random.choice((17, 19, 21)), random.choice((17, 19, 21))
        source = np.zeros((h, w), dtype=np.int16)
        pivot = np.array((h // 2, w // 2)) + (random.randint(-2, 2), random.randint(-2, 2))
        if anchored:
            r, c = pivot
            source[r-1:r+2, c-1:c+2] = 9
        movers = []
        for shape in random.sample(SHAPES, len(SHAPES)):
            pos = pivot + (random.randint(-6, 4), random.randint(-6, 4))
            points = np.array(shape) + pos
            if (points < 0).any() or (points >= (h, w)).any():
                break
            if np.any(source[tuple(points.T)]):
                break
            # Keep same-color shapes as individual 4-connected components.
            if movers and any(np.any(np.abs(old[:, None] - points).sum(axis=2) <= 1) for old in movers):
                break
            source[tuple(points.T)] = color
            movers.append(points)
        if len(movers) != len(SHAPES):
            continue
        if anchored:
            center = 2 * pivot
        elif family == 'content_rotation':
            whole = np.concatenate(movers)
            center = whole.min(axis=0) + whole.max(axis=0)
        else:
            center = np.array((h - 1, w - 1))
        output = source.copy()
        if not copy:
            output[output == color] = 0
        for points in movers:
            moved = transform(2 * points - center, origin_turn) + center
            if np.any(moved % 2):
                break
            footprint = transform(points, shape_turn)
            target = footprint - footprint.min(axis=0) + moved.min(axis=0) // 2 + shift
            if (target < 0).any() or (target >= (h, w)).any() or np.any(output[tuple(target.T)]):
                break
            output[tuple(target.T)] = color
        else:
            if not np.array_equal(output, source):
                return dict(input=source.tolist(), output=output.tolist())
    raise RuntimeError(f'Could not generate an example for {family}')


def tasks(family, count, seed, relative=False):
    random = Random(seed)
    for index in range(count):
        color = random.randint(1, 7)
        if family == 'canvas_reflection':
            code = random.choice((4, 5, 6, 7))
        else:
            code = random.choice((1, 2, 3))
        if relative or family == 'independent_orientation':
            footprint = (code & 4) + (code + 2) % 4
        else:
            footprint = code
        offset = random.randint(-1, 1)
        if family in ACQUISITION:
            shift = (offset, -offset + 1) if relative else (offset, offset)
        else:
            shift = (random.randint(-2, 2), random.randint(-2, 2))
        examples = [example(random, family, code, footprint, shift, color) for _ in range(5)]
        yield f'{family}-{index:02}', examples[:3], examples[3:]


def measure(examples, mode, budget, cards, milliseconds=None):
    totals = dict(tasks=0, found_fit=0, correct_in_pool=0, correct_consensus=0, wrong_consensus=0,
                  exhausted=0, first_fit_work=0, render_checks=0, witness_constraints=0, search_cpu_seconds=0.0)
    for _, demos, queries in examples:
        start = process_time()
        problem = Problem(demos, ('zero',))
        deadline = start + milliseconds / 1000 if milliseconds is not None else None
        result = search(problem, mode, budget, cards, deadline)
        totals['search_cpu_seconds'] += process_time() - start
        inputs = [np.asarray(query['input']) for query in queries]
        groups, undefined = predictions(result, inputs)
        decided = next(iter(groups)) if result.complete and len(groups) == 1 and not undefined else None
        answer = tuple(tuple(map(tuple, query['output'])) for query in queries)
        totals['tasks'] += 1
        totals['found_fit'] += bool(result.programs)
        totals['correct_in_pool'] += answer in groups
        totals['correct_consensus'] += decided == answer
        totals['wrong_consensus'] += decided is not None and decided != answer
        totals['exhausted'] += result.complete
        totals['first_fit_work'] += result.first_fit_work or result.work
        totals['render_checks'] += result.render_checks
        totals['witness_constraints'] += result.support_checks
    totals['search_cpu_seconds'] = round(totals['search_cpu_seconds'], 4)
    return totals


def run(count, budgets, time_limits):
    training = [item for index, name in enumerate(ACQUISITION) for item in tasks(name, count, 311+index)]
    cards = acquire([search(Problem(demos, ('zero',))) for _, demos, _ in training])
    relative_training = [item for index, name in enumerate(ACQUISITION)
                         for item in tasks(name, count, 411+index, relative=True)]
    adapted = acquire([search(Problem(demos, ('zero',))) for _, demos, _ in relative_training])
    report = {}
    timed = {}
    for index, name in enumerate(HOLDOUT):
        examples = list(tasks(name, count, 822+index))
        report[name] = {limit: {mode: measure(examples, mode, limit, cards)
                               for mode in ('forward', 'constraint', 'learned')} for limit in budgets}
        timed[name] = {limit: {mode: measure(examples, mode, 6000, cards, milliseconds=limit)
                              for mode in ('forward', 'constraint', 'learned')} for limit in time_limits}
        if name == 'independent_orientation':
            for limit in budgets:
                report[name][limit]['adapted'] = measure(examples, 'learned', limit, adapted)
            for limit in time_limits:
                timed[name][limit]['adapted'] = measure(examples, 'learned', 6000, adapted, milliseconds=limit)
    return dict(acquisition=len(training), adapted_acquisition=len(relative_training),
                families=report, cpu_ms=timed, cards=[asdict(card) for card in cards],
                adapted_cards=[asdict(card) for card in adapted])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', type=int, default=20, help='Tasks per family')
    parser.add_argument('--budget', type=int, nargs='+', default=(64, 256, 6000))
    parser.add_argument('--cpu-ms', type=int, nargs='+', default=(5, 10, 20))
    parser.add_argument('--save-model', type=Path)
    args = parser.parse_args()
    report = run(args.tasks, args.budget, args.cpu_ms)
    if args.save_model:
        args.save_model.write_text(json.dumps(report['cards'], indent=2) + '\n')
    print(json.dumps(report, indent=2))
