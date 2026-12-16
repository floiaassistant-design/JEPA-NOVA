import unittest

import torch

from drag_memory import basis, informed, scenes
from grid_precision import grid


class DragTests(unittest.TestCase):
    def test_closed_form(self):
        x = torch.tensor([[2., 1., 3., 4.], [1., 1., 0., 0.]])
        d = x[:, 2:]
        torch.testing.assert_close(informed(x, .2), d/2+d/3)
        torch.testing.assert_close(informed(x, 0), 2*d)

    def test_axis_symmetry(self):
        x = torch.randn(4, 8, 2, 4)
        torch.testing.assert_close(basis(x[..., [1, 0, 3, 2]], True),
                                   basis(x, True).flip(-2))
        torch.testing.assert_close(basis(x, True)[..., :2], basis(x, False))

    def test_paired_initial_step(self):
        a, b = [scenes(64, 77, k) for k in (.04, .24)]
        torch.testing.assert_close(a[:, :, 1]-a[:, :, 0], b[:, :, 1]-b[:, :, 0])
        for side in (48, 192):
            rounded = grid(a, side)[0]
            self.assertLessEqual((rounded-a).abs().max().item(), 12/side+1e-6)
