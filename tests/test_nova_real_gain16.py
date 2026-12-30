import unittest

import numpy as np

from nova_real_gain16 import evaluate, passes, summarize, triplets


class RealGainTests(unittest.TestCase):
    def test_strict_gate(self):
        row = dict(fading=.98, local=1., blend=1., cumulative=1.)
        self.assertTrue(passes(row, dict(fading=1.)))
        self.assertFalse(passes(row, dict(fading=.98)))
        self.assertFalse(passes(dict.fromkeys(row, 0.), dict(fading=0.)))

    def test_triplet_boundaries(self):
        frames = np.random.default_rng(42).integers(0, 256, (6, 48, 64), dtype=np.int32)
        original = list(triplets(frames))
        frames[2] = 0
        changed = list(triplets(frames))
        for x, y in zip(original[0][:2]+original[1], changed[0][:2]+changed[1]):
            np.testing.assert_array_equal(x, y)
        self.assertFalse(np.array_equal(original[0][2], changed[0][2]))

    def test_reset_and_split(self):
        d = np.ones((2, 2))
        data = [(d, d, d)]*7
        row = summarize(data)
        self.assertAlmostEqual(row["first_six"]["fading"], .25/6)
        self.assertEqual(row["rest"]["fading"], 0.)
        self.assertEqual(row, summarize(data))

    def test_static_control(self):
        result = evaluate(np.full((24, 48, 64), 100, np.int32))
        self.assertEqual(result["triplets"], 8)
        self.assertEqual(len(result["shuffled"]), 5)
        self.assertFalse(result["success"])

    def test_hindsight_bounds(self):
        from nova_ceiling16 import bounds
        d = np.ones((2, 32, 48))
        y = d.copy()
        y[0, :16] = 0
        result = bounds(d, y)
        self.assertEqual(result["block"], 0.)
        self.assertEqual(result["frame"], .125)
        self.assertEqual(result["clip"], .1875)
        self.assertEqual(result["local"], .25)
        self.assertEqual(result["saturated_active"], .5)
        self.assertIsNone(bounds(0*d, y)["saturated_active"])
