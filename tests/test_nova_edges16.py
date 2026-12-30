import unittest

import numpy as np

from nova_edges16 import forecasts, measure, evaluate, check


class EdgeTests(unittest.TestCase):
    def test_blur_and_blend(self):
        frame = np.zeros((44, 64), np.int32)
        frame[22, 32] = 160
        out = forecasts(frame, frame)
        self.assertEqual(out["blur"].sum(), 160)
        self.assertEqual(out["blur"][16, 24], 40)
        np.testing.assert_array_equal(out["blend"], out["still"])

    def test_signed_and_temporal(self):
        target = np.array([[[0, 8], [0, 8]]]*2)
        r = measure({"still": 8-target, "exact": target}, target)
        self.assertEqual(r["changed_edges"], 4)
        self.assertAlmostEqual(r["scores"]["still"]["edge"], 8/255)
        self.assertAlmostEqual(r["scores"]["still"]["changing"], 16/255)
        self.assertEqual(r["scores"]["exact"]["edge"], 0)

    def test_static(self):
        r = evaluate(np.zeros((8, 52, 64), np.int32), 3)
        self.assertEqual(r["count"], 2)
        self.assertIsNone(r["scores"]["blend"]["changing"])
        self.assertIn("variation", check(r["scores"]))
