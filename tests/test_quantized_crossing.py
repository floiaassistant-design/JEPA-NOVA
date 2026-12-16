import unittest

import torch

from quantized_crossing import compensate, credit, fit, scenes, trial


class QuantizationTests(unittest.TestCase):
    def test_exact_limit(self):
        xy, _ = scenes(512, 123, False)
        torch.testing.assert_close(compensate(xy, step=0), fit(xy)["three"],
                                   rtol=1e-4, atol=1e-5)

    def test_shared_last_observation(self):
        # Exhaust the sixteen independent equiprobable +/- noise combinations.
        d = torch.tensor([-1., 1.])
        e = torch.cartesian_prod(d, d, d, d)
        x = e[:, :3].diff(dim=1)
        y = e[:, 3]-e[:, 2]
        torch.testing.assert_close(x.T@y/16, torch.tensor([0., -1.]))
        torch.testing.assert_close(x.T@x/16, torch.tensor([[2., -1.], [-1., 2.]]))

    def test_ties_and_support(self):
        torch.testing.assert_close(credit(torch.tensor([-1., 0., 1.])), torch.tensor([0., .5, 1.]))
        r = trial(47)["normal"]
        for score in r["scores"].values():
            self.assertAlmostEqual(score["identity"]*(1-r["fused"]/1024), score["total"], places=6)
