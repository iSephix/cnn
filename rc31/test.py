import json
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from .benchmark import corridor
from .card import execute
from .fields import condition, frame
from .network import initialize, loss
from .predict import predict, reserve, verified
from .recurrent import admission, trace


class NeuralTests(unittest.TestCase):
    def setUp(self):
        self.threads = threadpool_limits(limits=1)
        self.addCleanup(self.threads.restore_original_limits)

    def test_masked_backpropagation_matches_numerical_gradient(self):
        random = np.random.default_rng(42)
        data = random.normal(size=(5, 3, 7)).astype(np.float32)
        labels = np.array([0, 0, 0, 1, 2])
        weights = initialize(width=7, hidden=4, seed=18)
        allowed = np.asarray([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 1], [0, 0, 1]], dtype=bool)
        args = (data, labels, np.full(5, 0.2, dtype=np.float32), 4, 0.003, allowed)
        _, analytic = loss(weights, *args)
        for i in range(len(weights)):
            delta = np.zeros_like(weights)
            delta[i] = 0.001
            high, _ = loss(weights + delta, *args)
            low, _ = loss(weights - delta, *args)
            self.assertAlmostEqual(analytic[i], (high-low) / 0.002, delta=0.00015)

    def test_palette_permutation_preserves_relative_fields(self):
        grid = np.array(((0, 3, 3, 0), (0, 7, 0, 7), (0, 0, 0, 0)))
        color_swap = np.array([0, 1, 6, 8, 4, 5, 2, 9, 3, 7])
        original = frame(grid, (0, 3, 7, 2), guide=grid[::-1])
        swapped = frame(color_swap[grid], (0, 8, 9, 6), guide=color_swap[grid[::-1]])
        pairs = [(grid, np.where(grid == 7, 2, grid))]
        permuted = [(color_swap[x], color_swap[y]) for x, y in pairs]
        np.testing.assert_array_equal(condition([original], pairs)[0].fields,
                                      condition([swapped], permuted)[0].fields)

    def task(self):
        demos = [corridor(5+j, 2+j % 2, rotation=2*(j % 2)) for j in range(4)]
        query = corridor(11, 5, rotation=2)
        return {'train': demos, 'test': [{'input': query['input']}]}, query

    def test_card_roundtrip_preserves_predictions(self):
        task, query = self.task()
        candidates = predict(task, cards=True)
        chosen = verified(candidates)
        self.assertIsNotNone(chosen)
        card = json.loads(json.dumps(chosen['card']))
        self.assertEqual(execute(card, query['input']), query['output'])
        self.assertEqual(chosen['grids'], [query['output']])

    def test_recurrent_update_reaches_longer_corridor(self):
        task, query = self.task()
        decision = verified(predict(task, mode='recurrent'))
        self.assertIsNotNone(decision)
        self.assertEqual(decision['grids'], [query['output']])
        grid = np.asarray(query['input'])
        # The seed cannot paint cells that it cannot yet reach.
        masks = admission(grid, (0, 2, 8), 0).reshape(*grid.shape, 3)
        self.assertEqual(int(masks[:, :, 1].sum()), 2)
        unsupported = grid.copy()
        unsupported[0, 0] = 2
        self.assertIsNone(trace(grid, unsupported, 0))

    def test_reserve_keeps_both_distinct_baseline_attempts(self):
        first, second, candidate = [[1]], [[2]], [[3]]
        rows = [dict(grids=[candidate, candidate], demonstrations=2, folds=1)]
        original = [dict(attempt_1=first, attempt_2=first), dict(attempt_1=first, attempt_2=second)]
        expanded = reserve(original, rows)
        self.assertEqual(expanded[0], dict(attempt_1=first, attempt_2=candidate))
        self.assertEqual(expanded[1], original[1])

    def test_refuses_test_outputs(self):
        task, query = self.task()
        task['test'] = [query]
        with self.assertRaisesRegex(ValueError, 'unlabeled'):
            predict(task)


if __name__ == '__main__':
    unittest.main()
