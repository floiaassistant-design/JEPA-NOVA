import unittest

import torch

from displacement_moments import MomentModel, moments


class MomentTests(unittest.TestCase):
    def test_one_hot_and_flat(self):
        c = torch.eye(8).unsqueeze(-1)
        signed, distance = moments(c)
        torch.testing.assert_close(signed[:, 0], torch.tensor([0,1,2,3,0,-3,-2,-1])/3)
        torch.testing.assert_close(distance[:, 0], torch.tensor([0,1,2,3,4,3,2,1])/3)
        for value in moments(torch.ones_like(c)):
            self.assertTrue((value == 0).all())

    def test_temporal_reversal(self):
        c = torch.rand(5, 8, 4)
        s, d = moments(c)
        sr, dr = moments(c.flip(1).roll(1, 1))
        torch.testing.assert_close(s, -sr)
        torch.testing.assert_close(d, dr)

    def test_constant_gradient_finite(self):
        m = MomentModel()
        out = m(torch.zeros(3, 144))[0]
        out.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))
