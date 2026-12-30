from collections import Counter
import unittest

import numpy as np

from nova_ablation18 import score_track
from nova_orientation18 import EMPTY, parameters
from nova_polar18 import bins, circular_scores, compare, observe, scene
from nova_texture18 import sample


class PolarTests(unittest.TestCase):
    def test_explicit_circular_search(self):
        rng = np.random.default_rng(42)
        old, new = rng.normal(size=(2, 2, 3, 12))
        brute = np.array([[max(np.sum(a*np.roll(c, k, axis=1))
                               for c in (b, b[:, ::-1]) for k in range(12))
                           for b in new] for a in old])
        np.testing.assert_allclose(circular_scores(old, new),
                                   [np.trace(brute)/2, np.trace(brute[:, ::-1])/2])

    def test_corners_and_mass(self):
        for size in (36, 39, 48, 57, 60, 75, 78):
            index = bins(size, size)
            self.assertEqual(set(index), set(range(37)))
            self.assertEqual(index[0], 36)

    def test_ambiguity_and_missing(self):
        rng = np.random.default_rng(19)
        pair = parameters(rng), parameters(rng)
        frame = scene(pair, 60, (0, 0), False, 'corners', [0, 0])
        view = observe(frame, Counter())
        self.assertIsNone(compare(view, view, Counter())['polar'])
        self.assertEqual(compare(view, view, Counter())['d4'], 0)
        self.assertIsNone(observe(EMPTY, Counter()))

    def test_prediction_before_missing(self):
        truth = np.array([[[1, 0]], [[2, 0]], [[3, 0]], [[4, 0]]])
        scores = score_track([truth[0], truth[1], np.empty((0, 2)), truth[3]], truth)
        self.assertEqual(scores['predictions'], [dict(hold=[1.0], velocity=[0.0]), None])
        self.assertEqual(scores['complete'], 3)

    def test_rotation_and_edge(self):
        a = np.arange(48*48).reshape(48, 48)
        np.testing.assert_array_equal(sample(a, 0, (0, 0)), a)
        np.testing.assert_array_equal(sample(a, np.pi/2, (0, 0)), np.rot90(a))
        np.testing.assert_array_equal(sample(a, 0, (5, 0))[5:], a[:-5])
