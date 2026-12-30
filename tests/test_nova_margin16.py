import unittest

import numpy as np

from nova_margin16 import GRID, decide, match, passes, support
from nova_neighbors16 import detect, vote


class MarginTests(unittest.TestCase):
    def test_tied_match(self):
        a = np.zeros((48, 64), np.int32)
        v, margin = match(a, a, GRID, with_margin=True)
        self.assertFalse(v.any())
        self.assertFalse(margin.any())
        self.assertFalse(decide(a, a, a)[2][:, 1:].any())
        self.assertFalse(any(detect(a, a, a)))

    def test_support_direction(self):
        visible = np.zeros((32, 48), bool)
        visible[0, 5] = True
        bar = np.zeros((48, 64), bool)
        bar[:, 9] = True
        self.assertEqual(support(visible, (bar,), 0, 2)[1].sum(), 0)
        self.assertEqual(support(visible, (bar,), 0, -2)[1].sum(), 1)

    def test_abstention_cost(self):
        row = dict(n=100, always=dict(false_rate=.4, recall=.8),
                   both=dict(straight=80, turns=80, false_rate=.1, recall=.74))
        self.assertFalse(passes(row))
        row["both"]["recall"] = .76
        self.assertTrue(passes(row))

    def test_neighbors(self):
        v = np.zeros_like(GRID)
        v[[5, 6], 1] = 1
        self.assertEqual(vote(-v, v), [True, True, True, False])
        v[11, 1] = -1
        self.assertFalse(vote(-v, v)[-1])
        v[11, 1] = 1
        self.assertTrue(vote(-v, v)[-1])
        self.assertFalse(vote(v, v)[-1])

    def test_pan(self):
        a = np.random.default_rng(42).integers(0, 256, (48, 64), dtype=np.int32)
        b, c = np.roll(a, 2, 1), np.roll(a, 4, 1)
        self.assertFalse(any(detect(a, b, c)))
        self.assertTrue(all(detect(c, b, c)))
        self.assertTrue(decide(a, b, c)[2].all())
