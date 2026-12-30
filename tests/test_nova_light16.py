import unittest

import numpy as np

from nova_light16 import forecast, move, score, trial


class LightTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(16).integers(48, 208, (36, 64), dtype=np.int32)

    def test_alignment(self):
        for kind in ("static", "uniform", "opposed"):
            past = move(self.x, kind, -1)
            jump, _, aligned = forecast(past+24, self.x)
            self.assertAlmostEqual(jump, 24)
            ref = forecast(past, self.x)[1]
            np.testing.assert_array_equal(aligned["vectors"], ref["vectors"])
            np.testing.assert_array_equal(aligned["image"], ref["image"])

    def test_counterfactual(self):
        past = move(self.x, "uniform", -1)
        info = forecast(past, self.x)
        forward = score(self.x, move(self.x, "uniform", 1), info)
        reverse = score(self.x, past, info)
        self.assertEqual(forward["raw_disagreement"], 0)
        self.assertLess(forward["raw_mse"], reverse["raw_mse"])

    def test_seam(self):
        rows = trial(4, 2)["results"]
        for r in rows.values():
            self.assertAlmostEqual(r["aligned_mse"], (r["aligned_seam"]+2*r["aligned_outer"])/3)
