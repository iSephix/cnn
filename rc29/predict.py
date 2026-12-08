"""Generate and integrate independently verified object-program predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from rc28.predict import merge, read

from .acquire import Card
from .search import Problem, consensus, predictions, search


def infer(task, mode='learned', budget=6000, cards=()):
    demos = task['train']
    queries = task['test']
    if not demos or not queries or any('output' in query for query in queries):
        raise ValueError('Expected demonstrations and unlabeled queries')
    inputs = [np.asarray(query['input']) for query in queries]
    result = search(Problem(demos), mode, budget, cards)
    groups, undefined = predictions(result, inputs)
    decision = next(iter(groups)) if result.complete and len(groups) == 1 and not undefined else None
    data = dict(complete=result.complete, work=result.work, render_checks=result.render_checks,
                witness_constraints=result.support_checks, explanations=len(result.programs),
                prediction_groups=len(groups), undefined=undefined,
                candidate_grids=[[[list(row) for row in grid] for grid in group] for group in groups],
                verified=None)
    if decision is None or len(demos) < 2:
        return data

    for index, pair in enumerate(demos):
        heldout = search(Problem(demos[:index] + demos[index+1:]), mode, budget, cards)
        expected = (tuple(map(tuple, pair['output'])),)
        if consensus(heldout, [np.asarray(pair['input'])]) != expected:
            return data
    data['verified'] = dict(family='object correspondence',
                            grids=data['candidate_grids'][0],
                            folds=len(demos),
                            programs=[asdict(program) for program in groups[decision]])
    return data


def process(job):
    path, mode, budget, cards = job
    return path.stem, infer(read(path), mode, budget, cards)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('blind', type=Path)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--mode', choices=('forward', 'constraint', 'learned'), default='learned')
    parser.add_argument('--budget', type=int, default=6000)
    parser.add_argument('--model', type=Path, default=Path(__file__).with_name('model.json'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cards = tuple(Card(**entry) for entry in read(args.model)) if args.mode == 'learned' else ()
    baseline = read(args.baseline)
    jobs = [(path, args.mode, args.budget, cards) for path in sorted(args.blind.glob('*.json'))]
    with ProcessPoolExecutor(args.workers) as executor:
        reports = dict(executor.map(process, jobs))
    result = {key: merge(baseline[key], report['verified']) for key, report in reports.items()}
    args.output.write_text(json.dumps(result, separators=(',', ':')) + '\n')
    if args.audit:
        args.audit.write_text(json.dumps(reports, separators=(',', ':')) + '\n')
