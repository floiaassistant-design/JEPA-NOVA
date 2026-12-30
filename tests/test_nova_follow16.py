import unittest

import numpy as np

from nova_follow16 import GRID, alerts, cases, match
from nova_video16 import predict


class FollowTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.a = self.rng.integers(0, 256, (48, 64), dtype=np.int32)

    def test_reference(self):
        b = self.rng.integers(0, 256, self.a.shape, dtype=np.int32)
        v = match(self.a, b, GRID)
        actual = np.vstack([b[i:i+8, j:j+8] for i, j in GRID+v])
        ref = predict(self.a, b)["local"].reshape(4, 8, 6, 8)
        np.testing.assert_array_equal(actual, ref.transpose(0, 2, 1, 3).reshape(-1, 8))

    def test_motion_and_turn(self):
        b = np.roll(self.a, 3, 1)
        c = np.roll(b, 3, 1)
        v, straight = alerts(self.a, b, c)
        np.testing.assert_array_equal(v[:, 1], -3)
        self.assertFalse(straight.any())
        self.assertTrue(alerts(c, b, c)[1].all())

    def test_mask_fallback(self):
        b = np.roll(self.a, -2, 0)
        for flag in (True, False):
            mask = np.full(b.shape, flag)
            np.testing.assert_array_equal(match(self.a, b, GRID, mask), match(self.a, b, GRID))

    def test_paired_coverage(self):
        clear, blocked = list(cases(self.rng, 0, 3))
        _, a, b, c, visible, masks = blocked
        self.assertLess(visible.sum(), clear[4].sum())
        v, base = alerts(a, b, c)
        vm, extra = alerts(a, b, c, masks)
        np.testing.assert_array_equal(v, vm)
        np.testing.assert_array_equal(base, extra[:, :3])
        self.assertEqual(extra.shape, (24, 5))
