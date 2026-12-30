import unittest

import numpy as np

from nova_direction16 import forecasts, crop


class DirectionTests(unittest.TestCase):
    def test_signed_half_step(self):
        x = np.tile(np.arange(64, dtype=np.int32)*2, (38, 1))
        for d in (-5, -1, 1, 5):
            out, mask = forecasts(x, x+d)
            self.assertTrue(mask.all())
            np.testing.assert_array_equal(out["blend"], crop(x)+1.5*d)
            np.testing.assert_array_equal(out["reverse"], crop(x)+.5*d)
            np.testing.assert_array_equal(out["symmetric"], crop(x+d))

    def test_static(self):
        x = np.zeros((44, 64), np.int32)
        out, mask = forecasts(x, x)
        self.assertFalse(mask.any())
        for image in out.values():
            np.testing.assert_array_equal(image, crop(x))
