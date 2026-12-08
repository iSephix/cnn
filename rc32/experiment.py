"""Train and ablate recurrent program synthesis without passing labels to inference."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from time import process_time

import json
from threadpoolctl import threadpool_limits

from .acquire import Card, acquire
from .curriculum import SOURCE_FAMILIES, VALIDATION_FAMILIES, HOLDOUT_FAMILIES, dataset
from .policy import Policy, fit, trace
from .search import infer


def blind(doc):
    return {'train': doc['train'], 'test': [{'input': row['input']} for row in doc['test']]}


def load(path):
    return json.loads(path.read_text())


def source(path):
    task = load(path)
    demos = task['train']
    if not demos:
        return None
    sample = {'train': demos, 'test': [{'input': demos[0]['input']}]}
    result = infer(sample, budget=90, depth=4)
    if result['candidates']:
        program = result['candidates'][0]['program']
        if program:
            return path.stem, sample, program
    return None


def candidate_fits(result, answer):
    return answer in [item['grids'] for item in result['candidates']]


def keep_cards(model, library, budget):
    tasks = dataset(VALIDATION_FAMILIES, 5, 1946, novel=True)

    def evaluate_set(cards):
        accepted = []
        covered = []
        for _, _, task, answer, _ in tasks:
            result = infer(task, model, cards, budget=budget)
            covered.append(candidate_fits(result, answer))
            accepted.append(answer in [row['grids'] for row in result['candidates'][:2]])
        return sum(accepted), sum(covered)

    reference = evaluate_set(())
    expansion = evaluate_set(library)
    best = reference
    retained = ()
    # Validate additions one at a time to avoid accepting a bundle that hides regressions.
    for card in library[:8]:
        candidate = retained + (card,)
        score = evaluate_set(candidate)
        if score > best:
            retained, best = candidate, score
    return retained, {'tasks': len(tasks), 'plain_pass2': reference[0], 'plain_pool': reference[1],
                      'all_cards_pass2': expansion[0], 'all_cards_pool': expansion[1],
                      'retained_pass2': best[0], 'retained_pool': best[1]}


def train(args):
    if args.revalidate:
        model = load(args.revalidate)
        policy = Policy.read(model['models']['feedback'])
        proposed = tuple(Card.read(record) for record in model['proposed_cards'])
        with threadpool_limits(limits=1):
            cards, validation = keep_cards(policy, proposed, args.budget)
        model['validation'] = validation
        model['cards'] = [card.encode() for card in cards]
        args.output.write_text(json.dumps(model, separators=(',', ':'))+'\n')
        print(json.dumps(validation | {'accepted_cards': len(cards)}, indent=2))
        return
    examples = dataset(SOURCE_FAMILIES, args.per_family, 733)
    training = [(key, task, path) for key, _, task, _, path in examples]
    natural_ids = []
    if args.natural:
        with ProcessPoolExecutor(args.workers) as executor:
            natural = [record for record in executor.map(source, sorted(args.natural.glob('*.json')), chunksize=4)
                       if record is not None]
        training.extend(natural)
        natural_ids = [record[0] for record in natural]

    with threadpool_limits(limits=1):
        models = {}
        for mode, root_only in (('root', True), ('feedback', False)):
            rng = Random(774)
            traces = [trace(task, program, rng, root_only) for _, task, program in training]
            models[mode] = fit(traces, root_only, epochs=args.epochs)
        library = acquire((key, path) for key, _, path in training)
        chosen, validation = keep_cards(models['feedback'], library, args.budget)
    model = {'models': {name: policy.encode() for name, policy in models.items()},
             'cards': [card.encode() for card in chosen],
             'proposed_cards': [card.encode() for card in library],
             'validation': validation, 'generated_traces': len(examples),
             'natural_training_ids': natural_ids, 'epochs': args.epochs}
    args.output.write_text(json.dumps(model, separators=(',', ':'))+'\n')
    print(json.dumps({k: model[k] for k in ('generated_traces', 'validation', 'epochs')}
                     | {'natural_traces': len(natural_ids), 'accepted_cards': len(chosen)}, indent=2))


def settings(artifact):
    return {key: Policy.read(value) for key, value in artifact['models'].items()}, tuple(
        Card.read(record) for record in artifact['cards'])


def solve_job(job):
    key, task, modes, budget, milliseconds, weights, advisor = job
    models, cards = weights
    output = {}
    for mode in modes:
        start = process_time()
        deadline = start+milliseconds/1000 if milliseconds else None
        kwargs = {'budget': budget, 'deadline': deadline}
        if mode == 'proposal-only':
            kwargs.update(advisory=advisor, proposal_only=True)
        if mode == 'advised':
            kwargs.update(advisory=advisor, policy=models['feedback'], cards=cards)
        if mode == 'root':
            kwargs.update(policy=models['root'])
        if mode == 'feedback':
            kwargs.update(policy=models['feedback'])
        if mode == 'cards':
            kwargs.update(policy=models['feedback'], cards=cards)
        result = infer(task, **kwargs)
        output[mode] = dict(candidates=result['candidates'], primitives=result['primitives'],
                            seconds=process_time()-start)
    return key, output


def evaluate(examples, weights, modes, budget, milliseconds, workers, advisory=None):
    advice = {} if advisory is None else advisory
    jobs = [(key, task, modes, budget, milliseconds, weights, advice.get(key, ()))
            for key, _, task, _, _ in examples]
    with threadpool_limits(limits=1):
        if workers == 1:
            predictions = dict(map(solve_job, jobs))
        else:
            with ProcessPoolExecutor(workers) as executor:
                predictions = dict(executor.map(solve_job, jobs, chunksize=1))
    by_mode = defaultdict(lambda: dict(tasks=0, pass1=0, pass2=0, pool=0, predictions=0,
                                       primitives=0, seconds=0.0, solved=[], covered=[]))
    by_family = defaultdict(lambda: defaultdict(int))
    for key, family, _, target, _ in examples:
        for mode, results in predictions[key].items():
            grids = [row['grids'] for row in results['candidates']]
            totals = by_mode[mode]
            totals['tasks'] += 1
            totals['pass1'] += target in grids[:1]
            totals['pass2'] += target in grids[:2]
            totals['pool'] += target in grids
            totals['predictions'] += bool(grids)
            totals['primitives'] += results['primitives']
            totals['seconds'] += results['seconds']
            if target in grids[:2]:
                totals['solved'].append(key)
                by_family[family][mode] += 1
            if target in grids:
                totals['covered'].append(key)
    return {'budget': budget, 'cpu_ms': milliseconds, 'totals': dict(by_mode),
            'families_pass2': {family: dict(counts) for family, counts in by_family.items()}}


def natural_tasks(directory, excludes):
    examples = []
    for path in sorted(directory.rglob('*.json')):
        if path.stem in excludes:
            continue
        doc = load(path)
        key = path.stem
        examples.append((key, path.parent.name, blind(doc), [row['output'] for row in doc['test']], ()))
    return examples


def adviser_fixture(directory):
    generated = dataset(HOLDOUT_FAMILIES, 1, 1471, novel=True)
    records = [(f'Q{index}', 'generated', task, answer, ())
               for index, (_, _, task, answer, _) in enumerate(generated, start=1)]
    ids = ('28a6681f', 'dd6b8c4b', 'd35bdbdc', 'b6f77b65')
    for index, key in enumerate(ids, start=7):
        doc = load(directory/(key+'.json'))
        records.append((f'Q{index}', 'public-arc2', blind(doc),
                        [row['output'] for row in doc['test']], ()))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    fit_command = commands.add_parser('train')
    fit_command.add_argument('output', type=Path)
    fit_command.add_argument('--natural', type=Path)
    fit_command.add_argument('--revalidate', type=Path, help='Recheck the library of a frozen model')
    fit_command.add_argument('--per-family', type=int, default=72)
    fit_command.add_argument('--epochs', type=int, default=23)
    fit_command.add_argument('--budget', type=int, default=128)
    fit_command.add_argument('--workers', type=int, default=5)
    score = commands.add_parser('evaluate')
    score.add_argument('model', type=Path)
    score.add_argument('--natural', type=Path)
    score.add_argument('--output', type=Path)
    score.add_argument('--fixture', type=Path)
    score.add_argument('--adviser-fixture', type=Path, help='Path to official ARC-AGI-2 public evaluation')
    score.add_argument('--advice', type=Path)
    score.add_argument('--budget', type=int, default=128)
    score.add_argument('--cpu-ms', type=int)
    score.add_argument('--tasks', type=int, default=20, help='Generated tasks per final family')
    score.add_argument('--modes', nargs='+', default=('fixed', 'root', 'feedback', 'cards'),
                       choices=('fixed', 'root', 'feedback', 'cards', 'proposal-only', 'advised'))
    score.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    if args.command == 'train':
        train(args)
        return
    artifact = load(args.model)
    weights = settings(artifact)
    if args.fixture:
        examples = [tuple(row) for row in load(args.fixture)]
    elif args.adviser_fixture:
        examples = adviser_fixture(args.adviser_fixture)
    elif args.natural:
        examples = natural_tasks(args.natural, set(artifact['natural_training_ids']))
    else:
        examples = dataset(HOLDOUT_FAMILIES, args.tasks, 6107, novel=True)
    result = evaluate(examples, weights, args.modes, args.budget, args.cpu_ms, args.workers,
                      load(args.advice) if args.advice else None)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({mode: {name: value for name, value in outcome.items() if not isinstance(value, list)}
                      for mode, outcome in result['totals'].items()}, indent=2))


if __name__ == '__main__':
    main()
