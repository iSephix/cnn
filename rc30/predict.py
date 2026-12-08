"""Grid-level interface to jointly inferred scene interpretations."""
from dataclasses import asdict

from .intervals import infer
from .painting import solve as solve_paint
from .panels import solve as solve_panels


def grid(value):
    return tuple(map(tuple, value))


def predict(task, multi=True):
    train = task['train']
    queries = task['test']
    if not train or not queries or any('output' in query for query in queries):
        raise ValueError('Expected demonstrations and unlabeled queries')
    demos = tuple((grid(pair['input']), grid(pair['output'])) for pair in train)
    inputs = tuple(grid(query['input']) for query in queries)
    dimensions = [len(value) for pair in demos for value in pair] + [len(value) for value in inputs]
    axes = ('row',) if all(height == 1 for height in dimensions) else ('row', 'column')
    choices = {}
    if len(axes) > 1:
        for generate in (solve_panels, solve_paint):
            for output, candidate in generate(demos, inputs, multi).items():
                if output not in choices or candidate[0] < choices[output][0]:
                    choices[output] = candidate
    for axis in axes:
        for output, program in infer(demos, inputs, multi, axis).items():
            if output not in choices or program.complexity < choices[output][0]:
                choices[output] = program.complexity, {'axis': axis, 'intervals': asdict(program)}
    ranking = sorted(choices, key=lambda output: choices[output][0])
    return [{'grids': [[list(row) for row in board] for board in output],
             'program': choices[output][1], 'cost': choices[output][0]}
            for output in ranking]


def verified(task):
    candidates = predict(task)
    demos = task['train']
    if not candidates or len(demos) < 2:
        return None
    if len(candidates) > 1 and candidates[0]['cost'] == candidates[1]['cost']:
        return None
    for index, pair in enumerate(demos):
        fold = predict(dict(train=demos[:index] + demos[index+1:],
                            test=[{'input': pair['input']}]))
        if not fold or fold[0]['grids'] != [pair['output']]:
            return None
        if len(fold) > 1 and fold[0]['cost'] == fold[1]['cost']:
            return None
    return candidates[0]


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    import json
    from pathlib import Path

    from rc28.predict import merge, read

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--baseline', type=Path, help='Use verified predictions as an RC29 overlay')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    paths = sorted(args.tasks.glob('*.json')) if args.tasks.is_dir() else [args.tasks]
    if not paths:
        parser.error('No tasks found')
    baseline = read(args.baseline) if args.baseline else None
    with ProcessPoolExecutor(args.workers) as executor:
        cases = executor.map(verified if baseline is not None else predict, map(read, paths))
        result = {path.stem: merge(baseline[path.stem], case) if baseline is not None else case
                  for path, case in zip(paths, cases)}
    args.output.write_text(json.dumps(result, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
