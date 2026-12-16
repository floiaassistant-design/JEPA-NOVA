import unittest

import torch

from acceleration_crossing import trial, scenes, predict, fit, quantize, reliability


class AccelerationTests(unittest.TestCase):
    def test_exact_parabola(self):
        t = torch.tensor([-3., -2., -1., 1.])[:, None]
        xy = torch.tensor([2., 4.])+t*torch.tensor([1., -1.])+t.square()*torch.tensor([.1, -.2])
        torch.testing.assert_close(predict(xy[:3], {})["acceleration"], xy[3])

    def test_shock_is_future_only(self):
        x, idx = scenes(128, 42)
        y, ids = scenes(128, 42, shock=1.)
        torch.testing.assert_close(idx, ids)
        torch.testing.assert_close(x[:, :, :3], y[:, :, :3])
        self.assertGreater((x-y).abs().max().item(), .9)
        models = fit(scenes(512, 43, False)[0])
        h = x[:, 0, :3].clone()
        v = predict(h, models)
        h[:, 0] += 1
        w = predict(h, models)
        torch.testing.assert_close(v["two"], w["two"])
        self.assertFalse(torch.allclose(v["three"], w["three"]))

    def test_fusion(self):
        x = torch.zeros(3, 2, 4, 2)
        x[:, 1] = 1.
        x[0, 1, 0] = 0.
        x[1, 1, -1] = 0.
        self.assertEqual(quantize(x)[1].tolist(), [False, False, True])

    def test_uniform_uncertainty(self):
        r = reliability(torch.tensor([0., 2.]), torch.ones(2, 2), torch.tensor([0, 1]),
                        dict(radius=1., temperature=.5))
        self.assertEqual(r["coverage"], .5)
        self.assertEqual(r["opposite_pair_brier"], .25)
        self.assertEqual(r["brier"], .25)

    def test_trial_end_to_end(self):
        r = trial(17)
        self.assertIn("coverage", r["shock"]["scores"]["three"])
        self.assertEqual(len(r["matrices"]["three"]), 4)
