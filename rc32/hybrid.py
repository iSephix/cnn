"""Fit RC31 neural concept heads as terminal edits of RC32 programs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time

from threadpoolctl import threadpool_limits

from rc31.predict import predict as neural

from .experiment import blind, load, settings
from .search import infer


def case(job):
    key, task, models, cards, budget, heads, iterations = job
    with threadpool_limits(limits=1):
        start = process_time()
        solver = infer(task, models['feedback'], cards, budget=budget, intermediate=heads)
        only_neural = neural(task, iterations=iterations, folds=False)
        fitted = []
        n = len(task['train'])
        for node in solver['intermediate']:
            demos = [{'input': state.grid.tolist(), 'output': pair['output']}
                     for state, pair in zip(node.scenes, task['train'])]
            queries = [{'input': state.grid.tolist()} for state in node.scenes[n:]]
            result = neural({'train': demos, 'test': queries}, iterations=iterations, folds=False, geometry=False)
            fitted.extend(dict(candidate, prefix=node.path) for candidate in result)
        return key, {'symbolic': solver['candidates'], 'plain_neural': only_neural, 'composed': fitted,
                     'primitives': solver['primitives'], 'neural_heads': len(solver['intermediate']), 'cpu_seconds': process_time()-start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('tasks', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--budget', type=int, default=128)
    parser.add_argument('--heads', type=int, default=3)
    parser.add_argument('--iterations', type=int, default=40)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    models, cards = settings(load(args.model))
    paths = sorted(args.tasks.rglob('*.json'))
    cases = []
    for path in paths:
        doc = load(path)
        # Query labels appear only in the scorer below.
        cases.append((path.stem, blind(doc), [pair['output'] for pair in doc['test']]))
    jobs = [(key, task, models, cards, args.budget, args.heads, args.iterations) for key, task, _ in cases]
    with ProcessPoolExecutor(args.workers) as executor:
        predictions = dict(executor.map(case, jobs, chunksize=2))
    hits = {source: [] for source in ('symbolic', 'plain_neural', 'composed')}
    for key, _, answers in cases:
        for source in hits:
            if any(row['grids'] == answers for row in predictions[key][source]):
                hits[source].append(key)
    report = {'tasks': len(cases), 'hits': hits,
              'new_with_composition': sorted(set(hits['composed'])-set(hits['symbolic'])-set(hits['plain_neural'])),
              'primitives': sum(row['primitives'] for row in predictions.values()),
              'heads': sum(row['neural_heads'] for row in predictions.values()),
              'cpu_seconds': sum(row['cpu_seconds'] for row in predictions.values())}
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'tasks': report['tasks'], 'hits': {key: len(value) for key, value in hits.items()},
                      'heads': report['heads'], 'cpu_seconds': report['cpu_seconds']}, indent=2))


if __name__ == '__main__':
    main()
