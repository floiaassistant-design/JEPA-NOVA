import unittest

import numpy as np

from nova_contrast14 import ARMS, evaluate, scores, trial
from nova_sudden14 import detect, scene


class ContrastTest(unittest.TestCase):
    def test_baseline_and_invariances(self):
        _, obs, p, _, _ = scene(42, 3, 32, "partial", steps=12, ar=.5)
        raw, idx = detect(obs, p)
        s = scores(obs, p)
        np.testing.assert_allclose(s["raw"].min(1), raw)
        np.testing.assert_array_equal(s["raw"].argmin(1), idx)
        shifted = scores(3*obs + obs[:, :, :1], p)
        for arm in ARMS[1:]:
            np.testing.assert_allclose(shifted[arm], s[arm])
        offset = scores(obs + obs[:, :1], p)
        np.testing.assert_allclose(offset["increments"], s["increments"])

    def test_degenerate(self):
        s = scores(np.ones((4, 4, 5, 2)), np.ones((4, 5)))
        for arm in ARMS[1:]:
            np.testing.assert_allclose(s[arm], 1)

    def test_prefix_and_hidden_group(self):
        data = scene(23, 8, 48, "copies", steps=12, ar=.95)
        def predict():
            result = evaluate(data, 4, np.eye(4), dict.fromkeys(ARMS, .4), True)
            return [result[a]["mse"] for a in ARMS]
        before = predict()
        data[1][:, 4:] = np.nan
        data[3][:, 4:] = np.nan
        data[4][:] = 0
        self.assertEqual(predict(), before)

    def test_replay(self):
        self.assertEqual(trial(4, 64, 32), trial(4, 64, 32))
