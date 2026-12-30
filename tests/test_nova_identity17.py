import unittest

import numpy as np

from nova_identity17 import assignments, extract, measure, patterns, worlds
from nova_turn17 import scene


class IdentityTests(unittest.TestCase):
    def test_clones_are_observationally_identical(self):
        for test in ("E17k", "E17l"):
            past, ends = worlds(np.random.default_rng(42), test, "clone")
            self.assertFalse(past[2].any())
            np.testing.assert_array_equal(*ends)
            self.assertEqual(extract(ends[0]).shape, (2, 12, 12))

    def test_equal_histograms(self):
        x, y = patterns(np.random.default_rng(7), "distinct")
        np.testing.assert_array_equal(np.sort(x.ravel()), np.sort(y.ravel()))

    def test_swap_and_mirror(self):
        a = patterns(np.random.default_rng(8), "distinct")[None]
        scores = assignments(a, a[:, ::-1, :, ::-1])
        self.assertAlmostEqual(scores["mirror"][0, 1], 1.)
        self.assertEqual(scores["mirror"].argmax(1)[0], 1)
        self.assertEqual(assignments(a, a)["6"].argmax(1)[0], 0)

    def test_abstention(self):
        r = measure({"mirror": np.array([[.9, .8], [.1, .5], [.1, .8]])}, np.array([0, 1, 1]))
        self.assertEqual(r["accepted"], 1)
        self.assertEqual(r["precision"], 1.)
        self.assertEqual(r["yield_rate"], 1/3)

    def test_separation_control(self):
        def generate(gap):
            return next(scene(np.random.default_rng(54), (0, 1), 2, 1,
                              [("solo", 0, False, False)], separation=gap))
        _, a, b, targets = generate(0)
        _, x, y, other = generate(12)
        np.testing.assert_array_equal(a, x)
        np.testing.assert_array_equal(b, y)
        for k in targets:
            np.testing.assert_array_equal(targets[k], other[k])
