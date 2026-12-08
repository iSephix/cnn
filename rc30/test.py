import unittest

from .predict import predict, verified


def row(*values):
    return [list(values)]


class JointInferenceTests(unittest.TestCase):
    def test_selects_paired_intervals_for_fill(self):
        demonstrations = [
            (row(0, 3, 0, 3, 0, 0, 3, 0, 3), row(0, 3, 3, 3, 0, 0, 3, 3, 3)),
            (row(2, 0, 0, 2, 0, 2, 0, 0, 2), row(2, 2, 2, 2, 0, 2, 2, 2, 2)),
        ]
        task = {'train': [{'input': x, 'output': y} for x, y in demonstrations],
                'test': [{'input': row(0, 4, 0, 0, 4, 0, 4, 0, 0, 4)}]}
        result = predict(task)
        self.assertEqual(result[0]['grids'], [row(0, 4, 4, 4, 4, 0, 4, 4, 4, 4)])
        self.assertEqual(result[0]['program']['intervals']['parser'], 'pairs')
        self.assertEqual(predict(task, multi=False), [])

    def test_fits_a_panel_readout_across_translated_separator_positions(self):
        def example(colors, steps):
            grid = [[9] * (sum(steps) + 1) for _ in range(sum(steps) + 1)]
            y = 0
            for height, band in zip(steps, colors):
                x = 0
                for width, color in zip(steps, band):
                    for row_index in range(y, y + height):
                        for col_index in range(x, x + width):
                            grid[row_index][col_index] = color
                    x += width + 1
                y += height + 1
            return {'input': grid, 'output': colors}
        demos = [example([[2, 4], [7, 5]], (2, 3)), example([[3, 8], [2, 1]], (3, 2)),
                 example([[4, 2], [6, 8]], (4, 2))]
        query = example([[6, 8], [4, 7]], (2, 4))
        task = {'train': demos, 'test': [{'input': query['input']}]}
        result = predict(task)
        self.assertEqual(result[0]['grids'], [query['output']])
        self.assertEqual(result[0]['program']['layout'], 'separator')
        self.assertIsNotNone(verified(task))

    def test_object_region_parses_support_hole_filling(self):
        def example(ink, height, width):
            shape = [[0] * (width + 2) for _ in range(height + 2)]
            for r in range(1, height + 1):
                for c in range(1, width + 1):
                    if r in (1, height) or c in (1, width):
                        shape[r][c] = ink
            expected = [line[:] for line in shape]
            for r in range(2, height):
                for c in range(2, width):
                    expected[r][c] = 8
            return {'input': shape, 'output': expected}
        examples = [example(2, 4, 5), example(3, 5, 6), example(6, 5, 5)]
        task = {'train': examples[:2], 'test': [{'input': examples[2]['input']}]}
        self.assertEqual(predict(task)[0]['grids'], [examples[2]['output']])

    def test_rejects_labeled_queries(self):
        task = {'train': [{'input': row(1), 'output': row(2)}],
                'test': [{'input': row(3), 'output': row(4)}]}
        with self.assertRaisesRegex(ValueError, 'unlabeled'):
            predict(task)


if __name__ == '__main__':
    unittest.main()
