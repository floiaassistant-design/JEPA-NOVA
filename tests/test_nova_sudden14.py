import unittest

import numpy as np

from nova_sudden14 import MEMBERS, detect, evaluate, scene, trial


class SuddenTest(unittest.TestCase):
    def test_motion_and_permutation(self):
        _, obs, p, _, _ = scene(23, 1, 48, "partial")
        perm = [4, 1, 3, 0, 2]
        score, guess = detect(obs, p)
        other, idx = detect(obs[:, :, perm] + 12, p[:, perm])
        np.testing.assert_allclose(score, other)
        np.testing.assert_array_equal(MEMBERS[guess][:, perm], MEMBERS[idx])

    def test_known_triplet(self):
        obs = np.zeros((1, 4, 5, 2))
        obs[:, :, 1] = 2
        obs[:, :, 3] = -2
        score, guess = detect(obs, np.ones((1, 5)))
        self.assertEqual(score.item(), 0)
        np.testing.assert_array_equal(MEMBERS[guess[0]], [1, 0, 1, 0, 1])

    def test_prefix_and_oracle_isolation(self):
        data = scene(17, 4, 32, "copies")
        def predict():
            return evaluate(data, "copies", 4, .5, np.eye(4))
        first = predict()
        data[1][:, 4:] = np.nan
        data[3][:, 4:] = np.nan
        data[4][:] = 0
        second = predict()
        self.assertEqual(first["mse"]["detected"], second["mse"]["detected"])
        self.assertNotEqual(first["mse"]["oracle"], second["mse"]["oracle"])

    def test_streams_and_replay(self):
        self.assertEqual(trial(2, 64, 32), trial(2, 64, 32))
        a, b = [scene(2, i, 32, "independent") for i in (0, 1)]
        self.assertFalse(np.array_equal(a[1], b[1]))
