import unittest

import torch

from acceleration_crossing import quantize, scenes
from grid_precision import SIDES, grid, raster, visibility


class GridTests(unittest.TestCase):
    def test_grid(self):
        xy = scenes(64, 21)[0]
        q, visible = quantize(xy)
        observed, index = grid(xy, 48)
        torch.testing.assert_close(observed, q)
        self.assertTrue(torch.equal(visibility(index), visible))
        for side in SIDES:
            points, ids = grid(xy, side)
            self.assertLessEqual((points-xy).abs().max().item(), 12/side+1e-6)
            self.assertTrue(((ids >= 0) & (ids < side**2)).all())

    def test_marker_and_collision(self):
        ids = torch.tensor([[[7, 9], [9, 7], [8, 8], [5, 6]]])
        frames, rgb = raster(ids, torch.ones(1, 4, 2, 3), 48)
        self.assertFalse(visibility(ids).item())
        self.assertEqual(frames[0, 0].argmax().item(), 7)
        self.assertEqual(rgb[0, 2, 8].tolist(), [2.]*3)

    def test_velocity_residual(self):
        from curved_memory import VelocityResidual
        base = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.Tanh(),
                                   torch.nn.Linear(16, 2))
        model = VelocityResidual(base)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 114)
        x = torch.randn(4, 8, 2, 4)
        torch.testing.assert_close(model(x), base(x)+2*x[..., -2:])
