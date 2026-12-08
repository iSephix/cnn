"""Measure rule recovery, experiment choice, and transfer to new lattice shears."""
import json
from random import Random

import numpy as np

from .arithmetic import Equation, choose_experiment, infer, sign
from .lattice import predict


def arithmetic_benchmark(random):
    bound = 4096
    outcomes = {}
    for family in ('two_sum_chain', 'scaled_power', 'swapped_scaled_power', 'hidden_power_coordinates'):
        recovered = 0
        tested = 0
        queries = 0
        for _ in range(32):
            if family == 'two_sum_chain':
                p = random.randrange(3, 65)
                q = p**2 - 1
                observations = (Equation(((1, 0, 0), (1, 0, 1), (-1, 2, 0))),
                                Equation(((1, 1, 0), (1, 0, 1), (-(p+q), 0, 0))))
            elif family == 'hidden_power_coordinates':
                p, q = (random.randrange(17, 200) for _ in range(2))
                a, b = random.choice(((2, 2), (2, 3), (3, 2)))
                observations = (Equation(((1, a, 0), (1, 0, b), (-(p**a+q**b), 0, 0))),
                                Equation(((1, a, 0), (-1, 0, b), (q**b-p**a, 0, 0))))
            else:
                p = random.randrange(3, 14)
                degree = random.randrange(2, 4)
                shift = random.randrange(1, 5)
                q = (p**degree + shift) // 2
                remainder = p**degree - 2*q
                observations = (Equation(((1, degree, 0), (-2, 0, 1), (-remainder, 0, 0))),
                                Equation(((1, degree + 1, 0), (1, 0, 1),
                                          (-(p**(degree + 1)+q), 0, 0))))
                if family == 'swapped_scaled_power':
                    p, q = q, p
                    observations = tuple(eq.swapped() for eq in observations)
            scales = [(random.randrange(3), random.randrange(3)) for _ in observations]
            observations = [Equation(tuple((c, a+shift_a, b+shift_b) for c,a,b in eq.terms))
                            for eq, (shift_a, shift_b) in zip(observations, scales)]
            result = infer(observations, bound)
            recovered += result.solutions == ((p, q),)
            tested += result.tested
            for _ in range(8):
                a, b = random.randrange(1, 4), random.randrange(1, 4)
                unseen = Equation(((1, a, 0), (-1, 0, b), (1, 0, 0)))
                queries += result.predict(unseen) == sign(unseen.evaluate(p, q))
        outcomes[family] = dict(tasks=32, recovered=recovered, predicted_query_signs=queries,
                                query_count=256, exact_checks=tested)
    return dict(bound=bound, pairs_per_exhaustive_search=(bound-1)**2, families=outcomes)


def experiment_benchmark():
    # q = 2p - 1 leaves 128 feasible worlds in the box. The two feedback modes
    # permit the same threshold expressions and give different observations.
    equation = Equation(((1, 0, 1), (-2, 1, 0), (1, 0, 0)))
    initial = infer([equation], 257).solutions
    probes = [Equation(((1, 1, 0), (-p, 0, 0))) for p, _ in initial]
    results = {}
    for ordered in (False, True):
        counts = {}
        def traverse(hypotheses, depth):
            if len(hypotheses) == 1:
                counts[hypotheses[0]] = depth
                return
            _, partitions = choose_experiment(hypotheses, probes, ordered)
            for bucket in partitions.values():
                traverse(bucket, depth+1)
        traverse(initial, 0)
        results['comparison' if ordered else 'equality'] = dict(
            mean=sum(counts.values()) / len(counts), worst=max(counts.values()))
    return dict(hypotheses=len(initial), **results)


def lattice_example(random, height, width, shear, shape):
    # A unique color per cell makes the primitive lattice identifiable.
    colors = np.array(random.sample(range(0, 9), height * width)).reshape(height, width)
    phase = random.randrange(width)
    # Construct independently of the solver's class calculation.
    tile = np.concatenate([np.roll(colors, n*shear+phase, axis=1)
                           for n in range((shape[0]+height-1)//height)], axis=0)
    grid = np.tile(tile, (1, (shape[1]+width-1)//width))[:shape[0], :shape[1]]
    masked = grid.copy()
    top, left = random.randrange(1, shape[0] - 3), random.randrange(1, shape[1] - 3)
    masked[top:top+4, left:left+4] = 9
    return dict(input=masked.tolist(), output=grid.tolist())


def lattice_benchmark(random):
    results = {}
    for category, shears in (('rectangular', (0,)), ('skew', (1, 2, 3)), ('short_skew', (1, 2, 3))):
        counts = dict(tasks=48, full=0, rectangular_only=0, incorrect=0)
        for _ in range(counts['tasks']):
            height, width = random.choice(((1, 4), (2, 4), (2, 3), (3, 3)))
            shear = random.choice([value for value in shears if value < width])
            shapes = ((6, 11), (7, 12), (7, 10), (8, 14)) if category == 'short_skew' else (
                (10, 11), (11, 12), (12, 10), (13, 14))
            train = [lattice_example(random, height, width, shear, shape) for shape in shapes[:3]]
            query = lattice_example(random, height, width, shear, shapes[3])
            task = dict(train=train, test=[dict(input=query['input'])])
            for mode in ('full', 'rectangular_only'):
                prediction = predict(task, rectangular=(mode == 'rectangular_only'))
                if prediction is not None:
                    correct = prediction['grids'] == [query['output']]
                    counts[mode] += correct
                    counts['incorrect'] += not correct
        results[category] = counts
    return results


if __name__ == '__main__':
    report = dict(arithmetic=arithmetic_benchmark(Random(181)),
                  experiments=experiment_benchmark(),
                  lattice=lattice_benchmark(Random(821)))
    print(json.dumps(report, indent=2))
