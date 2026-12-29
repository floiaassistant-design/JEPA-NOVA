import unittest

import numpy as np

from nova_impact14 import combine, predict, streams, trial


class ImpactTest(unittest.TestCase):
    def test_irreversible_and_causal(self):
        obs = np.arange(40.).reshape(1, 4, 5, 2)
        p = np.ones((1, 5))
        labels = np.array([[-1, 0, 9, -1]])
        pred = predict(obs, p, labels, np.eye(2))
        np.testing.assert_allclose(pred[:, 0], obs[:, 0].mean(1))
        expected = combine(obs[:, 1:], np.array([1., 1., 1., 3., 3.]))
        np.testing.assert_allclose(pred[:, 1:], expected)
        labels[:] = -1
        np.testing.assert_allclose(predict(obs, p, labels, np.eye(2)), obs.mean(2))

    def test_generator_compatibility(self):
        args = (5, 10, 16, .95, .7)
        data = streams(*args, return_target=True)
        for a, b in zip(streams(*args), data[:-1]):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(data[-1].shape, (16, 96, 2))

    def test_replay_and_negative_oracle(self):
        r = trial(5, 16, 32, 64)
        self.assertEqual(r, trial(5, 16, 32, 64))
        for row in r["results"]:
            neg = row["independent"]["all"]
            self.assertEqual(neg["base"], neg["informed"])
