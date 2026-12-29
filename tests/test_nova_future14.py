import unittest

import numpy as np

from nova_future14 import ENC, features, scene, trial, weights


class FutureTest(unittest.TestCase):
    def test_projection_and_streams(self):
        np.testing.assert_allclose(ENC @ ENC.T, np.eye(2))
        a = scene(1, 0, 16, "independent")
        b = scene(1, 1, 16, "independent")
        self.assertFalse(np.array_equal(a[-1], b[-1]))
        self.assertEqual(trial(1, 48, 16), trial(1, 48, 16))

    def test_permutation_and_target_isolation(self):
        x, obs, h, y = scene(2, 3, 32, "partial")
        a = features(x, obs, h)
        y[:] = np.nan
        b = features(x, obs[:, ::-1], h[:, :, ::-1])
        for key in ("mean", "precision", "corrected"):
            np.testing.assert_allclose(a[key], b[key])

    def test_copies_and_surprise(self):
        h = scene(3, 2, 64, "copies")[2]
        p, w = weights(h)
        np.testing.assert_allclose(np.sort(p/w), np.tile([1, 1, 3, 3, 3], (64, 1)))
        a = scene(4, 4, 32, "surprise")
        b = scene(4, 4, 32, "independent")
        np.testing.assert_array_equal(a[2], b[2])
        self.assertFalse(np.array_equal(a[1], b[1]))
