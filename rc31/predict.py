"""Produce grid candidates from fitted palette-relative neural concept networks."""
from dataclasses import asdict, dataclass
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from rc28.predict import read

from .fields import condition, frame, role_table
from .geometry import dominant, views
from .network import fit
from .recurrent import solve as solve_recurrent


@dataclass(frozen=True)
class Config:
    background: str
    relational: bool
    hidden: int
    penalty: float = 0.0015
    compact: bool = False
    protect: bool = False


def palette(grids):
    # First appearance provides a deterministic, label-equivariant tie break.
    return tuple(dict.fromkeys(color for grid in grids for color in grid.ravel().tolist()))


def data(task):
    if not task['train'] or not task['test'] or any('output' in query for query in task['test']):
        raise ValueError('Expected demonstrations and unlabeled queries')
    before, after = map(list, zip(*[(np.asarray(e['input'], dtype=np.int16),
                                    np.asarray(e['output'], dtype=np.int16)) for e in task['train']]))
    queries = [np.asarray(e['input'], dtype=np.int16) for e in task['test']]
    return before, after, queries


def action_mask(source, config):
    if not config.protect:
        return None
    bg = 0 if config.background == 'zero' else dominant(source.grid)
    cells = source.grid.flatten()
    return (cells[:, None] == bg) | (cells[:, None] == np.array(source.colors))


def exact(model, frames, goals, config):
    return all(np.array_equal(model.predict(source, action_mask(source, config)), target)
               for source, target in zip(frames, goals))


def configurations(mode):
    for bg in ('zero', 'dominant'):
        if mode == 'nonlinear':
            yield Config(bg, True, 20)
        elif mode == 'linear':
            yield Config(bg, True, 0)
        elif mode == 'local':
            yield Config(bg, False, 20)
        elif mode == 'stencil':
            yield Config(bg, False, 20, compact=True, protect=True)
        else:
            raise ValueError('Expected nonlinear, linear, local or stencil mode')


def prep(raw, after, planes, config):
    vocab = palette(raw + after + [board for item in planes for board in item])
    return [frame(boards[0], vocab, config.background, config.relational,
                  guide=boards[1] if len(boards) > 1 else None, compact=config.compact)
            for boards in planes]


def solve_one(raw, after, planes, view, config, iterations=65, folds=True, initial=None, cards=False):
    n = len(after)
    before = [item[0] for item in planes[:n]]
    if config.protect and any(np.any((grid != (0 if config.background == 'zero' else dominant(grid)))
                                     & (grid != target)) for grid, target in zip(before, after)):
        return None
    scenes = prep(raw, after, planes, config)
    conditioned = condition(scenes, list(zip(before, after)))
    masks = [action_mask(source, config) for source in conditioned[:n]] if config.protect else None
    model = fit(conditioned[:n], after, config.hidden, iterations=iterations, penalty=config.penalty,
                initial=initial, masks=masks)
    if model is None or not exact(model, conditioned[:n], after, config):
        return None
    predictions = [model.predict(source, action_mask(source, config)).tolist() for source in conditioned[n:]]
    passed = 0
    if folds:
        for index in range(n):
            indices = [i for i in range(n) if i != index]
            ids = [*indices, index]
            before_fold = [before[i] for i in indices]
            after_fold = [after[i] for i in indices]
            # Rebuild the palette and roles from the fold, including held-out input only.
            held = prep([raw[i] for i in ids], after_fold, [planes[i] for i in ids], config)
            fold_view = condition(held, list(zip(before_fold, after_fold)))
            fold_masks = [action_mask(source, config) for source in fold_view[:-1]] if config.protect else None
            verifier = fit(fold_view[:-1], after_fold, config.hidden, iterations=iterations,
                           penalty=config.penalty, initial=initial, masks=fold_masks)
            if (verifier is not None and exact(verifier, fold_view[:-1], after_fold, config)
                    and exact(verifier, fold_view[-1:], [after[index]], config)):
                passed += 1
    result = {'grids': predictions, 'folds': passed, 'demonstrations': n,
              'view': asdict(view), 'background': config.background, 'relational': config.relational,
              'compact': config.compact, 'hidden': config.hidden, 'weights': len(model.weights),
              'iterations': model.iterations}
    if cards:
        result['card'] = dict(version=1, config=asdict(config), view=asdict(view),
                              weights=model.weights.tolist(), colors=list(scenes[0].colors),
                              roles=role_table(list(zip(before, after))).tolist())
    return result


def predict(task, mode='nonlinear', iterations=65, folds=True, geometry=True, initial=None, cards=False):
    train, after, query = data(task)
    if len(train) < 2 or all(np.array_equal(before, target) for before, target in zip(train, after)):
        return []
    results = {}
    if mode == 'recurrent':
        for bg in ('zero', 'dominant'):
            if bg == 'dominant' and all(dominant(grid) == 0 for grid in train+query):
                continue
            candidate = solve_recurrent(train, after, query, bg, iterations, folds, initial)
            if candidate is not None:
                key = json.dumps(candidate['grids'], separators=(',', ':'))
                if key not in results or candidate['folds'] > results[key]['folds']:
                    results[key] = candidate
        return sorted(results.values(), key=lambda row: -row['folds'])
    for view, planes in views(train, after, query, geometry):
        for config in configurations(mode):
            if config.background == 'dominant' and all(dominant(boards[0]) == 0 for boards in planes):
                continue
            candidate = solve_one(train+query, after, planes, view, config, iterations, folds, initial, cards)
            if candidate is not None:
                key = json.dumps(candidate['grids'], separators=(',', ':'))
                if key not in results or candidate['folds'] > results[key]['folds']:
                    results[key] = candidate
    return sorted(results.values(), key=lambda row: -row['folds'])


def verified(rows):
    eligible = [r for r in rows if r['folds'] == r['demonstrations']]
    return eligible[0] if len(eligible) == 1 else None


def reserve(baseline, rows):
    """Offer a neural prediction in copies of the original first attempt."""
    row = verified(rows) or (rows[0] if len(rows) == 1 else None)
    if row is None:
        return baseline
    guesses = row['grids']
    if len(guesses) != len(baseline):
        raise ValueError('Candidate query count mismatch')
    return [dict(old, attempt_2=guess) if old['attempt_1'] == old['attempt_2'] else old
            for old, guess in zip(baseline, guesses)]


def process(job):
    path, mode, iterations, folds, geometry, initial, cards = job
    with threadpool_limits(limits=1):
        return predict(read(path), mode, iterations, folds, geometry, initial, cards)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--mode', choices=('nonlinear', 'linear', 'local', 'stencil', 'recurrent'), default='nonlinear')
    parser.add_argument('--iterations', type=int, default=65)
    parser.add_argument('--same-shape', action='store_true')
    parser.add_argument('--initialization', type=Path, help='Use a meta-trained neural initialization')
    parser.add_argument('--cards', action='store_true', help='Include executable feedforward cards')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error('Expected at least one optimization iteration')
    baseline = read(args.baseline) if args.baseline else None
    if args.initialization and args.mode not in ('nonlinear', 'recurrent'):
        parser.error('Learned initialization requires nonlinear or recurrent mode')
    if args.cards and (baseline is not None or args.mode == 'recurrent'):
        parser.error('Card export requires standalone feedforward inference')
    initial = read(args.initialization)['weights'] if args.initialization else None
    paths = sorted(args.tasks.glob('*.json')) if args.tasks.is_dir() else [args.tasks]
    jobs = [(path, args.mode, args.iterations, True, not args.same_shape, initial, args.cards) for path in paths]
    with ProcessPoolExecutor(args.workers) as executor:
        output = {path.stem: reserve(baseline[path.stem], rows) if baseline is not None else rows
                  for path, rows in zip(paths, executor.map(process, jobs, chunksize=2))}
    args.output.write_text(json.dumps(output, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
