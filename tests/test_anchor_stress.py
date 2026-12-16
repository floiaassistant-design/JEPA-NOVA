import unittest

import torch

from anchor_stress import anchor, brighten, concentration, data


class AnchorTests(unittest.TestCase):
    def test_flip_keeps_target(self):
        x = data(2, 1, 20, (2, 3))["vision"]
        y = brighten(x)
        torch.testing.assert_close(y[:, 0], x[:, 0])
        torch.testing.assert_close(anchor(x, 0), anchor(y, 0))
        self.assertTrue(((y[:, 1:]-x[:, 1:]).sum((2, 3)) > .59).all())
        self.assertTrue((anchor(y, -1)*anchor(y, 0) == 0).all())

    def test_concentration(self):
        x = torch.tensor([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
        self.assertAlmostEqual(concentration(x).item(), .5)
        self.assertAlmostEqual(concentration(2*x+1).item(), .5)
        self.assertAlmostEqual(concentration(x[:, :1]).item(), 1.)
        self.assertTrue(torch.isfinite(concentration(x*0)))
