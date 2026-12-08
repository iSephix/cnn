"""Extend RC27's complete predictions with verified lattice reconstructions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from .lattice import predict as predict_lattice
from .legend import predict as predict_legend


def merge(baseline, candidate):
    if candidate is None:
        return baseline
    guesses = candidate['grids']
    if len(guesses) != len(baseline):
        raise ValueError('Candidate query count mismatch')
    if all(grid == row['attempt_1'] for grid, row in zip(guesses, baseline)):
        return baseline
    # Keep both original complete predictions when either already covers this candidate.
    if all(grid == row['attempt_2'] for grid, row in zip(guesses, baseline)):
        return baseline
    return [dict(row, attempt_2=grid if grid != row['attempt_1'] else row['attempt_2'])
            for grid, row in zip(guesses, baseline)]


def read(path):
    return json.loads(path.read_text())


def process(job):
    path, rectangular = job
    task = read(path)
    candidates = [candidate for candidate in (predict_lattice(task, rectangular), predict_legend(task))
                  if candidate is not None]
    if not candidates or any(candidate['grids'] != candidates[0]['grids'] for candidate in candidates):
        return path.stem, None
    return path.stem, candidates[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('blind', type=Path)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--rectangular', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    baseline = read(args.baseline)
    jobs = [(path, args.rectangular) for path in sorted(args.blind.glob('*.json'))]
    with ProcessPoolExecutor(args.workers) as executor:
        candidates = dict(executor.map(process, jobs))
    predictions = {key: merge(baseline[key], candidate) for key, candidate in candidates.items()}
    args.output.write_text(json.dumps(predictions, separators=(',', ':')) + '\n')
    if args.audit:
        args.audit.write_text(json.dumps({key: value for key, value in candidates.items()
                                         if value is not None}, indent=2) + '\n')
