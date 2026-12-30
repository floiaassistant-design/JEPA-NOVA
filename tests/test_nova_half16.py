import unittest

import numpy as np

from nova_half16 import refine
from nova_video16 import crop, predict


class HalfTests(unittest.TestCase):
    def test_half_ramp(self):
        for direction in (-1, 1):
            prev = np.tile(np.arange(64, dtype=np.int32)*2, (38, 1))
            now = prev+direction
            results = predict(prev, now, refine=refine)
            np.testing.assert_array_equal(results["half"], crop(now+direction))

    def test_integer_preserved(self):
        x = np.random.default_rng(42).integers(256, size=(36, 64), dtype=np.int32)
        y = np.roll(x, (-2, 1), axis=(0, 1))
        res = predict(x, y, refine=refine)
        np.testing.assert_array_equal(res["half"], res["local"])

    def test_limit(self):
        prev = np.tile(np.arange(64, dtype=np.int32)*2, (38, 1))
        out = predict(prev, prev+7, refine=refine)
        np.testing.assert_array_equal(out["half"], crop(prev+13))
