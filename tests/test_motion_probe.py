import unittest

import torch

from motion_probe import forecast
from spatial_correlation import Correlation


class MotionTests(unittest.TestCase):
    def test_constant_tie_prefers_persistence(self):
        x = torch.ones(3, 1, 24, 32)
        _, shifts = forecast(x, x)
        self.assertTrue((shifts == 0).all())

    def test_signed_shifts_and_crop(self):
        x = torch.rand(1, 1, 24, 32, generator=torch.Generator().manual_seed(7))
        for d in range(-3, 4):
            pred, shift = forecast(x, x.roll(d, -1))
            self.assertEqual(shift.item(), d)
            torch.testing.assert_close(pred["motion"], x.roll(2*d, -1)[..., 3:29].flatten(1))
            torch.testing.assert_close(pred["reverse"], x[..., 3:29].flatten(1))

    def test_centered_invariance_and_gradient(self):
        m = Correlation(center=True, gain=48)
        x = torch.rand(5, 3, 6, 8)
        out = m(x)[0]
        torch.testing.assert_close(out, m(x.roll(2, -1))[0], atol=1e-5, rtol=1e-5)
        out.square().mean().backward()
        self.assertGreater(m.encoder.weight.grad.norm().item(), 0)
