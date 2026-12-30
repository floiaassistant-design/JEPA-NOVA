import unittest

import numpy as np

from nova_orientation18 import (EMPTY, adaptive, d4_scores, decision, features,
                                parameters, render)
from nova_height18 import estimates


class OrientationTests(unittest.TestCase):
    def test_inverse_permutation_and_independent_angles(self):
        old = np.random.default_rng(42).normal(size=(2, 6, 6))
        old /= np.linalg.norm(old, axis=(1, 2), keepdims=True)
        new = np.stack([np.rot90(old[1]), np.rot90(old[0], 2)])
        scores = d4_scores(old, new)
        self.assertAlmostEqual(scores[1], 1)
        self.assertEqual(decision(scores), 1)
        self.assertEqual(decision(d4_scores(old, new[::-1])), 0)

    def test_alias_abstention(self):
        a = np.eye(6)/np.sqrt(6)
        pair = np.stack([a, np.rot90(a)])
        self.assertIsNone(decision(d4_scores(pair, pair)))

    def test_scale_and_missing(self):
        self.assertIsNone(features(EMPTY, EMPTY))
        rng = np.random.default_rng(42)
        params = parameters(rng), parameters(rng)
        def descriptor(size):
            return features(render(params, size, 0, False, 'grid', [0, 0]), EMPTY)[1]
        np.testing.assert_allclose(descriptor(36), descriptor(78))

    def test_non_divisible_uniform(self):
        mask = np.ones((41, 58), bool)
        xy = np.array([[14, 20], [44, 20]])
        np.testing.assert_array_equal(adaptive(mask*200, mask, xy), np.zeros((2, 6, 6)))

    def test_vertical_outlier(self):
        mask = np.zeros((90, 120), bool)
        mask[:20, :24] = True
        mask[80, :10] = True
        mask[15:35, 40:63] = True  # width 23, excluded
        mask[40:60, 80:104] = True
        out = estimates(mask)
        self.assertEqual(out['mid'].tolist(), [[11, 40], [91, 49]])
        self.assertEqual(out['median'].tolist(), [[11, 10], [91, 49]])
        self.assertEqual(out['mean'].tolist(), [[11, 11], [91, 50]])
        self.assertEqual(estimates(~np.ones_like(mask))['mean'].shape, (0, 2))
