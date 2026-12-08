"""Exercise spatial addressing independently of the public development tasks."""

import unittest

import numpy as np

from .bindings import predict, ranked_rails, stencil_palette
from .predict import overlay


def grid(*rows):
    return np.array([list(map(int, row)) for row in rows])


class BindingTests(unittest.TestCase):
    def test_stencil_phase_stops_when_its_leading_edge_stops(self):
        source = grid('000000', '012300', '000000', '055000', '055500',
                      '005550', '005550', '000550')
        expected = grid('000000', '012300', '000000', '011000', '012200',
                        '002330', '002330', '000330')
        np.testing.assert_array_equal(stencil_palette(source), expected)

        # A new palette and an unseen reflection of the stencil keep the same phase rule.
        recolor = np.array([0, 7, 9, 6, 4, 8])
        left = source.copy()
        left[3:] = left[3:, ::-1]
        left_expected = expected.copy()
        left_expected[3:] = left_expected[3:, ::-1]
        np.testing.assert_array_equal(stencil_palette(recolor[left]), recolor[left_expected])

    def test_rail_rank_uses_length_and_abstains_on_ties(self):
        source = grid('2000000', '2002000', '0005000', '0005020',
                      '0205050', '0505050', '0202020')
        expected = grid('2000000', '2002000', '0005000', '0005020',
                        '0205020', '0505020', '0202020')
        np.testing.assert_array_equal(ranked_rails(source), expected)
        source[3, 1] = 2
        source[4, 1] = 5
        self.assertIsNone(ranked_rails(source))

    def test_orientation_is_shared_and_query_labels_are_rejected(self):
        source = grid('2000000', '2002000', '0005000', '0005020',
                      '0205050', '0505050', '0202020')
        expected = source.copy()
        expected[4:6, 5] = 2
        palette = np.array([0, 1, 7, 3, 4, 8])
        demos = [dict(input=np.rot90(before).tolist(), output=np.rot90(after).tolist())
                 for before, after in ((source, expected), (palette[source], palette[expected]))]
        query = {'input': np.rot90(source).tolist()}
        candidate = predict({'train': demos, 'test': [query]})
        self.assertEqual(candidate['grids'], [np.rot90(expected).tolist()])
        with self.assertRaisesRegex(ValueError, 'unlabeled queries'):
            predict({'train': demos, 'test': [demos[0]]})

    def test_overlay_only_updates_eligible_predictions(self):
        task = [{'attempt_1': [[1]], 'attempt_2': [[2]]}]
        baseline = {'first': task, 'second': task}
        output = overlay(baseline, {'second': {'grids': [[[3]]]}})
        self.assertEqual(output, {'first': task, 'second': [{'attempt_1': [[1]], 'attempt_2': [[3]]}]})
        self.assertEqual(baseline['second'][0]['attempt_2'], [[2]])


if __name__ == '__main__':
    unittest.main()
