import unittest

import numpy as np

from nova_activity16 import group, evaluate, forecasts
from nova_video16 import predict
from nova_half16 import refine


class ActivityTests(unittest.TestCase):
    def test_bins(self):
        for n, label in ((0, "zero"), (1, "low"), (4, "low"), (5, "high")):
            self.assertEqual(group((np.arange(18) < n).reshape(3, 6)), label)

    def test_half_and_bounds(self):
        x = np.random.default_rng(16).integers(256, size=(32, 64), dtype=np.int32)
        for shift in (-3, 3):
            y = np.roll(x, shift, axis=0)
            out, mask = forecasts(x, y)
            self.assertEqual(mask.shape, (3, 6))
            np.testing.assert_array_equal(2*out["blend"]-out["still"],
                                          predict(x, y, refine=refine)["half"])

    def test_group_before_target(self):
        x = np.zeros((3, 32, 64), np.int32)
        x[2] = 255
        row = evaluate(x, 1)
        self.assertEqual(row["zero"]["count"], 1)
        self.assertEqual(row["high"]["count"], 0)
        self.assertEqual(row["all"]["scores"]["blend"]["mse"], 1.)
