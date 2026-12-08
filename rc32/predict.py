"""Generate executable scene-program hypotheses for blind ARC tasks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time

from threadpoolctl import threadpool_limits

from .experiment import load, settings
from .search import infer


def process(job):
    path, models, cards, mode, budget, cpu_ms, advisory = job
    with threadpool_limits(limits=1):
        deadline = process_time()+cpu_ms/1000 if cpu_ms else None
        policy = models.get(mode)
        result = infer(load(path), policy, cards if mode == 'feedback' else (),
                       advisory=advisory, budget=budget, deadline=deadline)
        return path.stem, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, default=Path(__file__).with_name('model.json'))
    parser.add_argument('--mode', choices=('fixed', 'root', 'feedback'), default='feedback')
    parser.add_argument('--advice', type=Path, help='JSON map of task IDs to typed program sketches')
    parser.add_argument('--budget', type=int, default=128)
    parser.add_argument('--cpu-ms', type=int)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    paths = sorted(args.tasks.glob('*.json')) if args.tasks.is_dir() else [args.tasks]
    advisory = load(args.advice) if args.advice else {}
    models, cards = settings(load(args.model)) if args.mode != 'fixed' else ({}, ())
    jobs = [(path, models, cards, args.mode, args.budget, args.cpu_ms, advisory.get(path.stem, ()))
            for path in paths]
    with ProcessPoolExecutor(args.workers) as executor:
        predictions = dict(executor.map(process, jobs, chunksize=2))
    args.output.write_text(json.dumps(predictions, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
