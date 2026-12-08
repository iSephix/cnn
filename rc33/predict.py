"""Use exactly verified spatial bindings to extend a two-attempt submission."""

import argparse
import json
from pathlib import Path

from rc28.predict import merge, read

from .bindings import predict


def scan(blind):
    paths = sorted(blind.glob('*.json'))
    if not paths:
        raise ValueError(f'No task JSON files in {blind}')
    candidates = {}
    for path in paths:
        candidate = predict(read(path))
        if candidate is not None:
            candidates[path.stem] = candidate
    return candidates


def overlay(baseline, candidates):
    predictions = baseline.copy()
    for task, candidate in candidates.items():
        predictions[task] = merge(baseline[task], candidate)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('blind', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--audit', type=Path)
    args = parser.parse_args()
    candidates = scan(args.blind)
    output = overlay(read(args.baseline), candidates) if args.baseline else candidates
    args.output.write_text(json.dumps(output, separators=(',', ':')) + '\n')
    if args.audit:
        args.audit.write_text(json.dumps(candidates, indent=2) + '\n')


if __name__ == '__main__':
    main()
