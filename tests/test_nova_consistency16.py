import unittest

import numpy as np

from nova_consistency16 import features, observe, ranking
from nova_attenuate16 import evaluate, predictions


class ConsistencyTests(unittest.TestCase):
    def test_features(self):
        u = np.array([[0, 0], [1, 0], [1, 0], [1, 0]])
        v = np.array([[0, 0], [1, 0], [-1, 0], [0, 1]])
        np.testing.assert_array_equal(features(u, v), [[0, 0, 0], [0, 1, 0],
                                                       [2, 1, 0], [1, 1, 0]])

    def test_tied_quartiles(self):
        y = np.array([True, False, False])
        r = ranking(np.ones(3), y, np.zeros((3, 3)))
        self.assertEqual(r["auc"], .5)
        for q in r["quartiles"]:
            self.assertAlmostEqual(q["loss_rate"], 1/3)
        self.assertEqual(ranking(y, y, np.zeros((3, 3)))["auc"], 1.)

    def test_blind_to_target(self):
        a, b, c, d = np.random.default_rng(42).integers(0, 256, (4, 48, 64), dtype=np.int32)
        before, after = observe(a, b, c, d), observe(a, b, c, c)
        for i in (0, 2, 3, 4):
            np.testing.assert_array_equal(before[i], after[i])
        self.assertFalse(np.array_equal(before[1], after[1]))

    def test_constant_pan_and_reversal(self):
        a = np.random.default_rng(1).integers(0, 256, (48, 64), dtype=np.int32)
        b = np.roll(a, 2, 1)
        out = predictions(a, b, np.roll(b, 2, 1))
        np.testing.assert_array_equal(out["vector"], out["local"])
        out = predictions(a, b, a)
        np.testing.assert_allclose(out["vector"], (2*out["still"]+out["local"])/3)

    def test_cost_balance(self):
        frames = np.random.default_rng(7).integers(0, 256, (8, 48, 64), dtype=np.int32)
        r = evaluate(frames)
        self.assertAlmostEqual(r["mse"]["vector"]-r["mse"]["local"],
                               (r["added"]-r["saved"])/r["blocks"])
