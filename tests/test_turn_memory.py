import math
import unittest

import torch

from drag_memory import slow
from individual_drag import project
from turn_memory import angle_of, forecast, rotate, turning


class TurnTests(unittest.TestCase):
    def test_exact_turns(self):
        d = torch.tensor([[2., 1.], [-1., 1.]])
        k = torch.tensor([[.05], [.23]])
        angle = torch.tensor([[.4], [-.4]])
        e = rotate(slow(d, k), angle)
        third = rotate(slow(e, k), angle)
        x = torch.cat((d, e), -1)
        torch.testing.assert_close(angle_of(x, .125, False), angle)
        torch.testing.assert_close(forecast(x, k, angle), third+rotate(slow(third, k), angle))

    def test_straight_and_stop(self):
        x = torch.randn(4, 8, 2, 4)
        torch.testing.assert_close(forecast(x, .1, torch.zeros_like(x[..., :1])), project(x, .1))
        for flag in (True, False):
            self.assertEqual(angle_of(torch.zeros(1, 4), .5, flag).item(), 0.)
        small = torch.tensor([[1., 0., 1., .01]])
        self.assertEqual(angle_of(small, .125, True).item(), 0.)

    def test_opposite_and_paired(self):
        a, angle = turning(64, 21, 25)
        b, _ = turning(64, 21, 0)
        torch.testing.assert_close(angle[:, 0], -angle[:, 1])
        torch.testing.assert_close(angle.abs(), torch.full_like(angle, math.radians(25)))
        torch.testing.assert_close(a[:, :, 1]-a[:, :, 0], b[:, :, 1]-b[:, :, 0])

    def test_soft_angle(self):
        from soft_turn import soft_angle
        x = torch.tensor([[2., 0., 1., .3], [2., 0., 1., -.3], [0., 0., 1., 0.]])
        result = soft_angle(x, .125)
        torch.testing.assert_close(result[0], -result[1])
        self.assertEqual(result[2].item(), 0.)
        self.assertLess(soft_angle(x, .5)[0].item(), result[0].item())
