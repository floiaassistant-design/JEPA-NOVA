import unittest

import torch

from drag_memory import informed, slow
from individual_drag import estimate, individual, project


class IndividualTests(unittest.TestCase):
    def test_exact_inverse_and_projection(self):
        d = torch.tensor([[2., 1.], [-1., 1.]])
        k = torch.tensor([[.05], [.23]])
        x = torch.cat((d, slow(d, k)), -1)
        torch.testing.assert_close(estimate(x, 0, False), k)
        torch.testing.assert_close(project(x, k), informed(x, k))

    def test_stop_and_rotation(self):
        x = torch.tensor([[0., 0., 0., 0.], [1., 2., 0., 0.], [0., 0., 1., 0.]])
        torch.testing.assert_close(estimate(x, .5), torch.full((3, 1), .14))
        self.assertTrue(torch.isfinite(project(x, .14)).all())
        y = torch.randn(4, 8, 2, 4)
        torch.testing.assert_close(project(y[..., [1, 0, 3, 2]], .15), project(y, .15).flip(-1))

    def test_independent_drag(self):
        xy, k = individual(128, 42, True)
        self.assertEqual(list(xy.shape), [128, 2, 4, 2])
        self.assertFalse(torch.equal(k[:, 0], k[:, 1]))
        self.assertTrue(((k >= .04) & (k <= .24)).all())

    def test_compact_predictions(self):
        from cross_speed import compact, compact_four, expanded
        from drag_memory import basis
        x = torch.randn(4, 8, 2, 4)
        w = torch.tensor([.1, -.5, .2, .4, -.1, .3])
        torch.testing.assert_close(compact(w)(x), expanded(x)@w)
        torch.testing.assert_close(compact_four(w[:4].tolist())(x), basis(x, True)@w[:4])
