import unittest

import numpy as np

from nova_past15 import advance, observe, predict, simulate, train_models, visual_step


class PastTests(unittest.TestCase):
    def test_wrap(self):
        step = visual_step(np.array([[5.9, -5.9]]), np.array([[-5.9, 5.9]]))
        np.testing.assert_allclose(step*.7, [[.2, -.2]])

    def test_no_inertia(self):
        v = np.ones((100, 2))
        a, _ = advance(v, 0., np.random.default_rng(10))
        b, _ = advance(-v, 0., np.random.default_rng(10))
        np.testing.assert_array_equal(a, b)

    def test_replace_future(self):
        models = train_models(4)
        obs, p, onset, pos, v, _ = simulate(4, 12, 8, .5, 1., .9)
        np.testing.assert_allclose(np.diff(pos, axis=1), .7*v[:, 1:])
        idx = onset[:, None]+np.arange(24, 48)
        rows = np.arange(8)[:, None]

        def forecasts():
            past = pos[rows, onset[:, None]+np.arange(23, 48)]
            z, centers = observe(past, models[0], np.random.default_rng(1))
            return predict(obs, p, idx, z, centers, dict(short=1., long=1., union=.5), models)

        before = forecasts()
        future = np.arange(96) > idx[:, 9:10]
        obs[future] *= -23
        pos[future] += 3
        after = forecasts()
        for key in before:
            for a, b in zip(before[key], after[key]):
                np.testing.assert_allclose(a.reshape(8, 24, -1)[:, :10],
                                           b.reshape(8, 24, -1)[:, :10], atol=1e-12)
        self.assertFalse(np.allclose(before["checked"][0], after["checked"][0]))

    def test_matched_ablation(self):
        from nova_past15 import evaluate
        models = train_models(9, ablation=True)
        args = (9, 12, 4, .5, 1., .9, dict(short=1., long=1., union=.5))
        ref = evaluate(*args, models[:3])
        data = evaluate(*args, models)
        for k in ref:
            self.assertEqual(ref[k], data[k])
        self.assertEqual(data["sensor_own"]["physical"], data["sensor_common"]["physical"])
        self.assertEqual(data["vision"]["physical"], data["vision_own"]["physical"])
