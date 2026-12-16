import unittest

import torch

from compact_turn import paired
from dual_turn import energy
from forecast_axis import predict
from rare_future import calibrate, distinct, weighted


class RareTests(unittest.TestCase):
    def test_frequency_and_permutation(self):
        points = torch.tensor([[[0., 2.], [0., 0.]]]).repeat(5, 1, 1)
        y = points[:, :, 0].clone()
        y[0, 0] = 2.
        p = calibrate(points, y)
        self.assertAlmostEqual(p, .8)
        q = calibrate(points.flip(-1), y)
        self.assertAlmostEqual(q, 1-p)
        torch.testing.assert_close(weighted(points, y, p), weighted(points.flip(-1), y, q))
        torch.testing.assert_close(weighted(points, y, .5), energy(points, y))

    def test_coincident(self):
        points = torch.ones(8, 2, 2)
        self.assertEqual(calibrate(points, torch.zeros(8, 2)), .5)
        self.assertFalse(distinct(points, points).any())
        truth = torch.eye(2).unsqueeze(0)
        self.assertTrue(distinct(truth.flip(-1), truth).all())

    def test_hidden_final_position(self):
        a, b = paired(64, 77)
        w = torch.randn(8, 2)
        self.assertTrue(torch.equal(predict(a, 192, w), predict(b, 192, w)))

    def test_logit_gradient(self):
        points = torch.tensor([[[0., 2.], [0., 0.]]])
        logit = torch.zeros((), requires_grad=True)
        loss = weighted(points, points[:, :, 0], logit.sigmoid()).mean()
        loss.backward()
        self.assertLess(logit.grad.item(), 0)
