"""Meta-train the initialization by adapting on demonstration-only tasks."""
import argparse
import json
from pathlib import Path
from random import Random

import numpy as np
from threadpoolctl import threadpool_limits

from rc28.predict import read

from .fields import condition
from .geometry import views
from .network import fit, initialize
from .predict import Config, prep


def episode_pairs(path):
    demos = read(path)['train']
    if len(demos) < 2:
        return None
    data = [(np.asarray(e['input'], dtype=np.int16), np.asarray(e['output'], dtype=np.int16))
            for e in demos]
    if all(np.array_equal(before, after) for before, after in data):
        return None
    return data


def train(paths, epochs=2, episodes=120, seed=241, inner_steps=18):
    """Move shared weights toward adapted networks from each sampled task."""
    rng = Random(seed)
    data = []
    for path in paths:
        demos = episode_pairs(path)
        if demos is None:
            continue
        inputs, labels = map(list, zip(*demos))
        proposals = list(views(inputs, labels, [], True))
        if proposals:
            data.append((path.stem, inputs, labels, proposals))
    if not data:
        raise ValueError('No supported training tasks')
    prior = None
    used = set()
    config = Config('zero', True, 20)
    for epoch in range(epochs):
        for name, inputs, labels, proposals in rng.sample(data, min(episodes, len(data))):
            _, planes = rng.choice(proposals)
            indices = list(range(len(inputs)))
            indices.remove(rng.choice(indices))
            x, y = [inputs[i] for i in indices], [labels[i] for i in indices]
            projected = [planes[i] for i in indices]
            frames = prep(x, y, projected, config)
            conditioned = condition(frames, list(zip([item[0] for item in projected], y)))
            if prior is None:
                prior = initialize(conditioned[0].fields.shape[-1], config.hidden, 17)
            model = fit(conditioned, y, config.hidden, iterations=inner_steps, penalty=config.penalty,
                        initial=prior)
            prior += (0.057/(1+epoch/2)) * (model.weights - prior)
            used.add(name)
    return {'version': 1, 'hidden': config.hidden, 'weights': prior.tolist(), 'seed': seed,
            'inner_steps': inner_steps, 'epochs': epochs, 'episode_count': epochs*min(episodes, len(data)),
            'training_ids': sorted(used)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--episodes', type=int, default=120)
    parser.add_argument('--inner-steps', type=int, default=18)
    args = parser.parse_args()
    if min(args.epochs, args.episodes, args.inner_steps) < 1:
        parser.error('Expected all training budgets to be positive')
    with threadpool_limits(limits=1):
        model = train(sorted(args.tasks.glob('*.json')), args.epochs, args.episodes, inner_steps=args.inner_steps)
    args.output.write_text(json.dumps(model, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
