import unittest
from itertools import product
from time import process_time

import numpy as np

from .acquire import acquire, compose, inverse
from .benchmark import ACQUISITION, tasks
from .predict import infer
from .search import Problem, consensus, predictions, search, turn


class ConstraintSearch(unittest.TestCase):
    def test_composition_matches_coordinate_transform(self):
        points = np.array(((2, 1), (-5, 3), (0, 7)))
        for left, right in product(range(8), repeat=2):
            self.assertEqual(compose(left, inverse(left)), 0)
            np.testing.assert_array_equal(turn(turn(points, right), left),
                                          turn(points, compose(left, right)))

    def test_propagation_preserves_exact_solution_set(self):
        for index, family in enumerate(('pivot_rotation', 'pivot_copy', 'independent_orientation')):
            for _, demos, queries in tasks(family, 3, 43+index):
                brute = search(Problem(demos), 'forward')
                filtered = search(Problem(demos), 'constraint')
                self.assertTrue(brute.complete and filtered.complete)
                self.assertTrue(brute.programs)
                self.assertEqual(set(brute.programs), set(filtered.programs))
                self.assertLess(filtered.render_checks, brute.render_checks)
                expected = tuple(tuple(map(tuple, query['output'])) for query in queries)
                self.assertEqual(consensus(filtered, [np.asarray(query['input']) for query in queries]), expected)

    def test_budget_and_time_limits_never_certify_partial_search(self):
        _, demos, queries = next(tasks('pivot_rotation', 1, 69))
        problem = Problem(demos)
        inputs = [np.asarray(query['input']) for query in queries]
        result = search(problem, budget=1)
        self.assertFalse(result.complete)
        self.assertIsNone(consensus(result, inputs))
        expired = search(problem, deadline=process_time()-1)
        self.assertFalse(expired.complete)
        self.assertEqual(expired.work, 0)

    def test_ambiguity_is_retained_and_refuses_a_prediction(self):
        grid = np.zeros((7, 7), dtype=int)
        grid[3, 3] = 2
        target = np.zeros_like(grid)
        target[3, 4] = 2
        query = np.zeros_like(grid)
        query[1, 1] = 2
        result = search(Problem([dict(input=grid, output=target)], ('zero',)))
        outputs, _ = predictions(result, [query])
        self.assertTrue(result.complete)
        self.assertGreater(len(outputs), 1)
        self.assertIsNone(consensus(result, [query]))

    def test_acquires_a_new_relative_orientation_and_transfers(self):
        donors = [search(Problem(demos, ('zero',)))
                  for family in ACQUISITION for _, demos, _ in tasks(family, 3, 411, relative=True)]
        cards = acquire(donors)
        self.assertIn(2, [card.offset for card in cards if card.stage == 'template'])
        _, demos, queries = next(tasks('independent_orientation', 1, 824))
        expected = tuple(tuple(map(tuple, query['output'])) for query in queries)
        inputs = [np.asarray(query['input']) for query in queries]
        learned = search(Problem(demos, ('zero',)), 'learned', 64, cards)
        constrained = search(Problem(demos, ('zero',)), 'constraint')
        self.assertIn(expected, predictions(learned, inputs)[0])
        complete = search(Problem(demos, ('zero',)), 'learned', 6000, cards)
        self.assertEqual(set(constrained.programs), set(complete.programs))

    def test_predict_requires_unlabeled_queries_and_verifies_each_fold(self):
        _, demos, queries = next(tasks('pivot_copy', 1, 73))
        with self.assertRaisesRegex(ValueError, 'unlabeled'):
            infer(dict(train=demos, test=queries))
        report = infer(dict(train=demos, test=[dict(input=query['input']) for query in queries]))
        self.assertEqual(report['verified']['grids'], [query['output'] for query in queries])
        self.assertEqual(report['verified']['folds'], len(demos))


if __name__ == '__main__':
    unittest.main()
