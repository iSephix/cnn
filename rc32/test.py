import json
from pathlib import Path
from random import Random
import unittest

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from .acquire import acquire
from .curriculum import dataset
from .goals import render_targets
from .policy import Policy, batch, fit, gradients, trace
from .programs import OPERATIONS, Scene, edit, run
from .search import infer


class SynthesisTests(unittest.TestCase):
    def setUp(self):
        self.threads = threadpool_limits(limits=1)
        self.addCleanup(self.threads.restore_original_limits)

    def test_inverse_goals_are_executable(self):
        grid = np.array([[0, 3, 0], [1, 0, 7]], dtype=np.int16)
        original = (('mirror', 1), ('scale', 2))
        target = run(grid, original)
        reductions = list(render_targets([target]))
        self.assertIn(original, [suffix for suffix, _ in reductions])
        for suffix, [latent] in reductions:
            np.testing.assert_array_equal(run(latent, suffix), target)

    def test_repair_replaces_the_wrong_shape_edit(self):
        source = [[[1, 0, 2], [0, 3, 4]], [[1, 0], [0, 3], [4, 2]]]
        path = (('orient', 7), ('mirror', 1))
        gold = [run(grid, path).tolist() for grid in source]
        task = {'train': [{'input': x, 'output': y} for x, y in zip(source, gold)],
                'test': [{'input': source[0]}]}
        advisory = [(('orient', 2), ('mirror', 1))]
        direct = infer(task, advisory=advisory, proposal_only=True)
        self.assertEqual(direct['candidates'], [])
        repaired = infer(task, advisory=advisory, budget=32)
        self.assertIn([gold[0]], [row['grids'] for row in repaired['candidates'][:2]])
        self.assertLessEqual(repaired['primitives'], 32)
        for card in repaired['candidates']:
            for before, after in zip(source, gold):
                self.assertEqual(run(before, card['program'], card['palette']).tolist(), after)
            self.assertEqual(run(source[0], card['program'], card['palette']).tolist(), card['grids'][0])

    def test_counts_a_card_once_per_task_and_generalizes_parameters(self):
        base = (('parse', 'zero:mono'), ('take', 'largest'))
        alternate = (('parse', 'zero:mixed'), ('take', 'smallest'))
        self.assertEqual(acquire([('same', base)]*4), ())
        library = acquire([('a', base), ('b', base), ('c', alternate)])
        self.assertEqual(library[0].support, 3)
        self.assertIn(('take', 'richest'), library[0].domains[1])

    def test_training_records_demonstrated_failures(self):
        _, _, task, _, program = dataset(('object_turn_scale',), 1, 775)[0]
        record = trace(task, program, Random(188))
        self.assertTrue(record[2].any())
        with self.assertRaisesRegex(ValueError, 'reproduce'):
            trace(task, (('parse', 'zero:mono'),), Random(188))
        adapted = fit([record], epochs=1, hidden=5)
        recovered = Policy.read(json.loads(json.dumps(adapted.encode())))
        for key in adapted.weights:
            np.testing.assert_array_equal(adapted.weights[key], recovered.weights[key])

    def test_backpropagates_through_previous_hidden_state(self):
        rng = np.random.default_rng(16)
        x, y, active, negative = batch([(rng.normal(size=(2, 4)), [1, 3],
                                        rng.random((2, len(OPERATIONS))) < .2)])
        negative[np.arange(2), 0, y[:, 0]] = 0
        w = {'in': rng.normal(0, .1, (4, 3)),
             'state': rng.normal(0, .1, (3, 3)),
             'out': rng.normal(0, .1, (3, len(OPERATIONS))),
             'bias': np.zeros(3), 'output': np.zeros(len(OPERATIONS))}

        def objective():
            state = np.zeros(3)
            total = 0
            for index in range(len(x)):
                state = np.tanh(x[index, 0] @ w['in'] + state @ w['state'] + w['bias'])
                scores = state @ w['out'] + w['output']
                target = scores[y[index, 0]]
                rivals = scores[negative[index, 0].astype(bool)]
                total += logsumexp(scores)-target + .5*np.logaddexp(0, rivals-target).mean()
            return total / len(x)

        analytical = gradients(w, x, y, active, negative)
        for key, index in (('in', (1, 0)), ('state', (1, 0)), ('out', (1, 3)), ('bias', (2,))):
            original = w[key][index]
            w[key][index] = original + .001
            high = objective()
            w[key][index] = original - .001
            low = objective()
            w[key][index] = original
            self.assertAlmostEqual((high-low)/.002, analytical[key][index], places=5)

    def test_rejects_labeled_queries_and_unknown_advice(self):
        grid = [[1, 0], [0, 2]]
        row = {'input': grid, 'output': grid}
        with self.assertRaisesRegex(ValueError, 'unlabeled'):
            infer({'train': [row], 'test': [row]})
        with self.assertRaisesRegex(ValueError, 'supported'):
            infer({'train': [row], 'test': [{'input': grid}]}, advisory=[(('unrecognized',),)])

    def test_default_checkpoint_uses_only_validated_cards(self):
        model = json.loads(Path(__file__).with_name('model.json').read_text())
        self.assertTrue(model['natural_training_ids'])
        self.assertGreaterEqual(model['validation']['retained_pass2'], model['validation']['plain_pass2'])
        if model['cards']:
            self.assertGreater((model['validation']['retained_pass2'], model['validation']['retained_pool']),
                               (model['validation']['plain_pass2'], model['validation']['plain_pool']))


if __name__ == '__main__':
    unittest.main()
