import unittest

import numpy as np

from nova_latent15 import (CASES, assess, dispersion, encode, evaluate,
                           fit, frames, render, streams)


class LatentTests(unittest.TestCase):
    def test_periodic_render(self):
        x = np.array([[.25, 11.5], [4., 7.]])
        np.testing.assert_allclose(render(x), render(x + [12, -12]))

    def test_frame_alignment(self):
        v = np.random.default_rng(16).normal(size=(3, 96, 2))
        start = np.zeros((3, 2))
        onset = np.array([24, 37, 47])
        enc = np.zeros(144), np.eye(144)
        z, target, truth, index = frames(v, start, onset, enc)
        np.testing.assert_array_equal(v[:, 17:][index].reshape(-1, 2), truth)
        for i in range(3):
            for j in (0, 7, 23):
                t = onset[i]+24+j
                pos = .7*v[i, :t].sum(0)
                np.testing.assert_allclose(z[24*i+j], encode(pos, enc))
                np.testing.assert_allclose(target[24*i+j], encode(pos+.7*v[i, t], enc))

    def test_no_future_input(self):
        v = np.ones((2, 96, 2))
        args = np.zeros((2, 2)), np.array([24, 24]), (np.zeros(144), np.eye(144))
        z, y, *_ = frames(v, *args)
        v[:, 48:] = 0
        other, future, *_ = frames(v, *args)
        np.testing.assert_array_equal(z[::24], other[::24])
        self.assertFalse(np.allclose(y[::24], future[::24]))

    def test_pipeline_and_collapse(self):
        models = fit(71)
        basis = models[0][1]
        np.testing.assert_allclose(basis.T @ basis, np.eye(12), atol=1e-10)
        data = streams(71, 11, 6, 0., .7, return_target=True, onset_stop=48)
        result = evaluate(data, np.zeros((6, 2)), dict(short=1., long=1., union=.5), models)
        self.assertEqual(result["oracle"]["physical"], 0.)
        result["checked"].update(dispersion(np.zeros((8, 12))))
        _, failures = assess([dict.fromkeys(CASES, result)])
        self.assertIn("partial:collapse", failures)
