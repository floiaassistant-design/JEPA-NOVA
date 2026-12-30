import unittest

import numpy as np

from nova_uncertain16 import ARMS, energy, evaluate, passes, predict, scene


class UncertainTests(unittest.TestCase):
    def test_energy(self):
        points = np.array([[[0.]], [[1.]]])
        np.testing.assert_allclose(energy(points, np.array([.75, .25]), points), [.0625, .5625])
        np.testing.assert_allclose(energy(points[:1], np.ones(1), points), [0, 1])

    def test_no_alert(self):
        pair = np.full((2, 48, 64), 100, dtype=np.int32)
        hit, points, samples, weights = predict(pair)
        self.assertFalse(hit)
        np.testing.assert_allclose(points, 100/255)
        np.testing.assert_array_equal(weights, [1])
        np.testing.assert_array_equal(points[0], samples[0])

    def test_cut(self):
        pair = scene(np.random.default_rng(42), False)
        hit, scores = evaluate(pair)
        self.assertTrue(hit)
        self.assertEqual(scores.shape, (4, len(ARMS), 4))
        np.testing.assert_array_equal(scores[:, -1, 1:], scores[:, -2, 1:])
        self.assertEqual(scores[0, ARMS.index("fallback"), 0], 0)
        self.assertGreater(scores[0, -1, 0], 0)

    def test_gate(self):
        scores = {k: dict(energy=1., mse=1., gradient_mae=1.) for k in ARMS}
        scores["distribution"].update(energy=.98, gradient_mae=1.02)
        self.assertTrue(passes(scores))
        scores["mean"]["energy"] = .99
        self.assertFalse(passes(scores))

    def test_montage(self):
        from nova_transfer_cut16 import evaluate
        clips = {k: np.full((128, 48, 64), v, np.int32) for k, v in (("a", 50), ("b", 150))}
        overall, sources = evaluate(clips)
        self.assertEqual(overall["cuts"], 7)
        self.assertEqual(sources["a"]["cuts"], 3)
        self.assertEqual(sources["b"]["cuts"], 4)
        self.assertEqual(overall["scores"]["still"]["mse"], 0.)
