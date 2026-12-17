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
