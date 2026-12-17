import unittest
from fractions import Fraction

import torch

from anticipate import ap, threshold, windows


class AnticipationTest(unittest.TestCase):
    def test_strict_history_and_horizon(self):
        pts = [Fraction(i, 30) for i in range(91)]
        index, y = windows(pts, [2200000])
        self.assertEqual(index[0].tolist(), list(range(52, 60)))
        self.assertEqual(y[:4].tolist(), [0, 1, 1, 0])
        with self.assertRaises(ValueError):
            windows(pts+[pts[-1]], [])

    def test_ties(self):
        y = torch.tensor([1., 0., 0., 1.], dtype=torch.double)
        self.assertEqual(ap(torch.ones(4), y), .5)
        self.assertEqual(ap(y, y), 1.)
        self.assertGreater(threshold(torch.ones(4), y), 1.)
