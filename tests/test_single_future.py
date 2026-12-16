import unittest

import torch

from compact_turn import paired
from dual_turn import energy
from single_future import observe, prepare


class SingleFutureTests(unittest.TestCase):
    def test_hidden_branch(self):
        a, b = paired(128, 42, train=True)
        obs = observe(a, b, 7)
        g = torch.Generator().manual_seed(40007)
        keep = torch.rand(len(a), generator=g) < .5
        a[~keep, :, 3] += 1
        b[keep, :, 3] -= 1
        self.assertTrue(torch.equal(obs, observe(a, b, 7)))
        self.assertEqual(list(obs.shape), [128, 2, 4, 2])

    def test_whitening(self):
        obs = observe(*paired(128, 11, train=True), 11)
        z, y, _, mean = prepare(obs, 192)
        flat = z.flatten(0, 1)
        torch.testing.assert_close(flat.T@(flat@mean-y.flatten()), torch.zeros_like(mean),
                                   rtol=0, atol=1e-8)

    def test_no_branch_order(self):
        points, y = torch.randn(32, 2, 2), torch.randn(32, 2)
        torch.testing.assert_close(energy(points, y), energy(points.flip(-1), y))

    def test_direction_control(self):
        from forecast_axis import aligned, match, orthogonal
        from single_future import spread
        p = torch.tensor([[[1., 3.], [1., 1.]], [[0., 0.], [1., 1.]]])
        rotated = orthogonal(p)
        torch.testing.assert_close(spread(rotated), spread(p))
        torch.testing.assert_close(rotated.mean(-1), p.mean(-1))
        self.assertEqual(aligned(p.flip(-1), p).tolist(), [True, False])
        self.assertFalse(aligned(rotated, p).any())
        self.assertEqual(match(p.flip(-1), p).sum().item(), 0.)
