import unittest

import numpy as np

from nova_direction16 import forecasts as reference
from nova_second16 import crop, evaluate, forecasts


class SecondTests(unittest.TestCase):
    def test_constant(self):
        frames = np.full((60, 48, 64), 100, np.int32)
        row = evaluate(frames)
        self.assertEqual(row["mean_weight"], 0.)
        self.assertEqual(row["wins"]["blend"], 0)
        self.assertFalse(row["success"])

    def test_translation(self):
        a = np.random.default_rng(42).integers(0, 256, (48, 64), dtype=np.int32)
        b = np.roll(a, 2, 1)
        out, w = forecasts(a, b)
        np.testing.assert_array_equal(w, 1.)
        np.testing.assert_array_equal(out["local"], crop(np.roll(a, 4, 1)))

    def test_reference_and_bounds(self):
        a, b = np.random.default_rng(24).integers(0, 256, (2, 48, 64), dtype=np.int32)
        out, w = forecasts(a, b)
        self.assertTrue(((0 <= w) & (w <= 1)).all())
        np.testing.assert_array_equal(out["blend"], reference(a, b)[0]["blend"])
        np.testing.assert_allclose(out["local"], (1-w)*out["still"]+w*out["full"])
