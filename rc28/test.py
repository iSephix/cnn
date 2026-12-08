import unittest
from itertools import product
from random import Random

import numpy as np

from .arithmetic import Equation, choose_experiment, infer
from .benchmark import lattice_example
from .lattice import Lattice, agree, predict, reconstruct
from .legend import predict as predict_legend
from .predict import merge


class ArithmeticTests(unittest.TestCase):
    def test_original_unknown_bases_and_unseen_collision(self):
        observations = [Equation(((1, 0, 0), (1, 0, 1), (-2, 1, 0))),
                        Equation(((1, 0, 0), (1, 2, 0), (-1, 1, 0), (-1, 0, 1)))]
        result = infer(observations, 4096)
        self.assertEqual(result.solutions, ((2, 3),))
        self.assertEqual(result.predict(Equation(((1, 2, 0), (-1, 0, 1), (-1, 0, 0)))), 0)
        self.assertLess(result.tested, 10)

    def test_reports_ambiguity_and_inconsistent_observations(self):
        relation = Equation(((1, 0, 1), (-2, 1, 0)))
        constraint = Equation(((1, 0, 1), (-11, 0, 0)))
        result = infer([relation], 20)
        self.assertEqual(len(result.solutions), 9)
        self.assertIsNone(result.predict(Equation(((1, 1, 0), (-6, 0, 0)))))
        self.assertEqual(result.predict(relation), 0)
        self.assertEqual(infer([relation, constraint], 20).solutions, ())

    def test_recovers_hidden_power_coordinates_and_rejects_nonpowers(self):
        difference = Equation(((1, 2, 0), (-1, 0, 3), (76, 0, 0)))
        equalities = [Equation(((1, 2, 0), (1, 0, 3), (-174, 0, 0))), difference]
        result = infer(equalities, 1000)
        self.assertEqual(result.strategy, 'power-coordinate elimination')
        self.assertEqual(result.solutions, ((7, 5),))
        noncube = Equation(((1, 2, 0), (1, 0, 3), (-175, 0, 0)))
        other_difference = Equation(((1, 2, 0), (-1, 0, 3), (77, 0, 0)))
        self.assertEqual(infer([noncube, other_difference], 1000).solutions, ())

    def test_exact_agreement_with_exhaustive_search(self):
        random = Random(87)
        domain = list(product(range(2, 25), repeat=2))
        for index in range(72):
            p, q = random.choice(domain)
            offset = random.randrange(-7, 8)
            scale = random.choice((-3, -2, 2, 3))
            first = Equation(((scale, 0, 1), (-1, 2, 0), (p**2 - scale*q, 0, 0)))
            second = Equation(((1, 1, 1), (offset, 1, 0), (-p*(q+offset), 0, 0)))
            observations = (first, second)
            if index % 3 == 1:
                observations = tuple(eq.swapped() for eq in observations)
            if index % 3 == 2:
                observations = (second,)
            observations = (Equation(((7, 1, 2), (-7, 1, 2))), *observations)
            expected = tuple(pair for pair in domain if all(eq.evaluate(*pair) == 0 for eq in observations))
            self.assertEqual(infer(observations, 24).solutions, expected)

    def test_experiment_selection_prefers_balanced_partitions(self):
        worlds = [(p, 2) for p in range(2, 11)]
        probes = [Equation(((1, 1, 0), (-p, 0, 0))) for p, _ in worlds]
        _, ordered = choose_experiment(worlds, probes)
        _, equality = choose_experiment(worlds, probes, ordered=False)
        self.assertEqual(max(map(len, ordered.values())), 4)
        self.assertEqual(max(map(len, equality.values())), 8)


class SpatialTests(unittest.TestCase):
    def test_skew_transfer_preserves_observations_and_unseen_size(self):
        random = Random(123)
        train = [lattice_example(random, 2, 4, 1, shape) for shape in ((10, 11), (11, 12))]
        query = lattice_example(random, 2, 4, 1, (12, 14))
        task = dict(train=train, test=[dict(input=query['input'])])
        self.assertEqual(predict(task)['grids'], [query['output']])
        full = predict(task)['cards'][0]['translations']
        rect = predict(task, rectangular=True)['cards'][0]['translations']
        self.assertEqual(full, [[2, 1], [0, 4]])
        self.assertEqual(rect, [[8, 0], [0, 4]])

    def test_refuses_missing_and_conflicting_residues(self):
        no_witness = np.array([[1, 9], [1, 9]])
        conflict = np.array([[1, 9], [2, 1]])
        self.assertIsNone(reconstruct(no_witness, 9, Lattice(1, 2, 0)))
        self.assertIsNone(reconstruct(conflict, 9, Lattice(1, 1, 0)))

    def test_refuses_two_lattices_that_disagree_on_a_query(self):
        query = np.array([[9, 1], [2, 9]])
        self.assertIsNone(agree([(9, Lattice(2, 1, 0)), (9, Lattice(1, 2, 0))], [query]))

    def test_affine_legend_transfers_to_new_dimensions_and_shear(self):
        def example(colors, shear):
            grid = np.zeros((22, 24), dtype=int)
            height, width = colors.shape
            grid[1:1+height, 1:1+width] = colors
            for i, j in product(range(height), range(width)):
                r, c = 7+3*i, 2+3*j+i*shear
                grid[r:r+2, c:c+2] = 9
            output = grid.copy()
            for i, j in product(range(height), range(width)):
                r, c = 7+3*i, 2+3*j+i*shear
                output[r:r+2, c:c+2] = colors[i, j]
            return dict(input=grid.tolist(), output=output.tolist())
        a = example(np.array([[1, 2, 3], [4, 5, 6]]), 0)
        b = example(np.array([[2, 3], [5, 8], [1, 4]]), 1)
        query = example(np.array([[8, 1, 4], [6, 2, 3], [7, 1, 4]]), 2)
        task = dict(train=[a, b], test=[dict(input=query['input'])])
        self.assertEqual(predict_legend(task)['grids'], [query['output']])

    def test_merge_retains_first_attempt_and_preserves_noop(self):
        baseline = [dict(attempt_1=[[1]], attempt_2=[[2]]), dict(attempt_1=[[4]], attempt_2=[[5]])]
        self.assertEqual(merge(baseline, dict(grids=[[[1]], [[4]]])), baseline)
        self.assertEqual(merge(baseline, dict(grids=[[[1]], [[3]]])),
                         [baseline[0], dict(attempt_1=[[4]], attempt_2=[[3]])])


if __name__ == '__main__':
    unittest.main()
