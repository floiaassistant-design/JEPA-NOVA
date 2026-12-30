import unittest

import numpy as np

from nova_gain16 import Gain, stream
from nova_motion16 import crossing, regions, scene


class MotionTests(unittest.TestCase):
    def test_partition(self):
        a, b, c, mask = scene(np.random.default_rng(42), 0, 3)
        groups = regions(mask)
        np.testing.assert_array_equal(groups[1:].sum(0), groups[0])
        self.assertTrue(groups[1].any() and groups[2].any())
        self.assertTrue(mask[groups[1]].all())
        self.assertFalse(mask[groups[3]].any())
        y, x = np.where(mask)
        np.testing.assert_array_equal(a[y+8, x+5], b[y+8, x+8])
        np.testing.assert_array_equal(c[y+8, x+11], b[y+8, x+8])

    def test_crossing(self):
        self.assertAlmostEqual(crossing([-1, 2, 4]), .75)
        self.assertIsNone(crossing([1, 2, 4]))
        self.assertIsNone(crossing([2, 2, 2]))

    def test_future_cannot_change_current_gain(self):
        d = np.ones((2, 2))
        rows = list(stream([(d, d, d), (d, d, -d), (d, d, d)]))
        other = list(stream([(d, d, d), (d, d, d), (d, d, d)]))
        self.assertEqual([x["gain"] for x in rows], [.5, 1., 0.])
        self.assertEqual([x["gain"] for x in other], [.5, 1., 1.])

    def test_memory(self):
        g = Gain(.9)
        g.observe(0., 0.)
        self.assertEqual(g.value(), .5)
        g.observe(2., 1.)
        self.assertEqual(g.value(), 1.)
        g.observe(0., 2.)
        self.assertAlmostEqual(g.value(), 1.8/2.9)
