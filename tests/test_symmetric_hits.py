import unittest

import torch

from symmetric_hits import compare, triplet


class SymmetryTest(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(triplet([5.0], 80), [40, 50, 60])
        self.assertIsNone(triplet([5.0], 58))
        self.assertIsNone(triplet([], 80))

    def test_order_and_ties(self):
        train = torch.eye(2, dtype=torch.double)
        scores = compare(train, {'a': train[[1, 0, 0]]})
        self.assertEqual((scores['before'], scores['after']), (1., .5))
        self.assertEqual(compare(train, {'a': train[[0, 0, 1]]})['mean'], scores['mean'])

    def test_reserved_manifest(self):
        import json
        from pathlib import Path
        films = json.loads(Path('reports/e12e.json').read_text())['sources']
        pairs = json.loads(Path('reports/e12d_pairs.json').read_text())
        train = {k[:10] for k, v in films.items() if len(v['ticks']) == 2}
        dates = set()
        for k, v in films.items():
            if len(v['ticks']) == 3:
                self.assertNotIn(k, pairs)
                self.assertNotIn(k[:10], train | dates)
                dates.add(k[:10])
                a, t, b = v['ticks']
                self.assertEqual(t-a, b-t)
                self.assertTrue(10 <= t-a <= 30)
        self.assertEqual(len(dates), 6)
        self.assertEqual(len({v['sha256'] for v in films.values()}), 11)
