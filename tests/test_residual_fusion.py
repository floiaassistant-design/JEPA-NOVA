import unittest
import torch

from residual_fusion import corrected, choose_cap, crossfit_residual, residual, CAPS


class ResidualFusionTests(unittest.TestCase):
    def test_exact_zero(self):
        audio = torch.tensor([.1, .2, .3])
        self.assertTrue(torch.equal(corrected(audio, torch.ones_like(audio), 0.), audio))

    def test_bound(self):
        a = torch.tensor([.1, .2, .3])
        self.assertTrue(torch.allclose(corrected(a, torch.tensor([-1., 0., 1.]), .1),
                                       torch.tensor([0., .2, .4])))

    def test_invalid(self):
        a = torch.zeros(3)
        for cap in (-1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                corrected(a, a, cap)
        with self.assertRaises(ValueError):
            corrected(a, a[:1], .1)

    def test_fallback(self):
        self.assertEqual(choose_cap({c: dict(f1=.6, recall=.8) for c in CAPS}), 0.)

    def test_recall_guard(self):
        self.assertEqual(choose_cap({0.: dict(f1=.6, recall=.8),
            .05: dict(f1=.62, recall=.79), .1: dict(f1=.7, recall=.7),
            .2: dict(f1=.6, recall=.8)}), .05)

    def test_tie(self):
        self.assertEqual(choose_cap({0.: dict(f1=.6, recall=.8),
            **{c: dict(f1=.65, recall=.8) for c in CAPS[1:]}}), .05)

    def test_constant_visual(self):
        records = []
        for i in range(3):
            a = torch.rand(12, 16, generator=torch.Generator().manual_seed(i))
            records.append(dict(labels=torch.arange(12)<6,
                inputs=dict(profile=a, blocks=torch.cat((a, torch.ones(12,4)),1))))
        model = crossfit_residual(records)
        self.assertTrue(torch.equal(residual(model, torch.ones(2,4)), torch.zeros(2)))

    def test_prefix(self):
        a, v = torch.arange(5.)/10, torch.linspace(-1,1,5)
        self.assertTrue(torch.equal(corrected(a,v,.1)[:2], corrected(a[:2],v[:2],.1)))
