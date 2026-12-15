import unittest

import torch

from blend_video import coefficients


class BlendTests(unittest.TestCase):
    def test_delayed_updates(self):
        a = torch.tensor([[1., 0.]]).repeat(8, 1)
        b = a.flip(1)
        target = .25*a + .75*b
        w = coefficients(a, b, target, 3)
        self.assertFalse(w[:3].any())
        torch.testing.assert_close(w[3:], torch.tensor([[.25, .75]]).repeat(5, 1)/1.02)
        target[2:] = 10
        torch.testing.assert_close(coefficients(a, b, target, 3)[:5], w[:5])
        with self.assertRaises(ValueError):
            coefficients(a, b, target, 0)

    def test_singular_and_zero(self):
        a = torch.ones(8, 3)
        w = coefficients(a, a, a, 1)
        torch.testing.assert_close(w[1:], torch.full((7, 2), 1/2.02))
        self.assertFalse(coefficients(0*a, 0*a, a, 1).any())

    def test_box_minimum_on_edges(self):
        a = torch.tensor([[1., 0.]]).repeat(3, 1)
        b = torch.tensor([[1., 1.]]).repeat(3, 1)
        for t, expected in (([2., 0.], [1., 1/2.03]), ([0., 1.], [0., 1/2.03])):
            goal = torch.tensor([t]).repeat(3, 1)
            w = coefficients(a, b, goal, 1)
            torch.testing.assert_close(w[-1], torch.tensor(expected))
            torch.testing.assert_close(coefficients(b, a, goal, 1), w.flip(1))
