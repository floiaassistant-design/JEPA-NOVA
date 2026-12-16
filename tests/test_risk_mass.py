import unittest

import torch

from rare_future import weighted
from risk_mass import acceptable, protect


class RiskTest(unittest.TestCase):
    def test_energy_bound(self):
        rng = torch.Generator().manual_seed(74)
        points = torch.randn(256, 2, 2, dtype=torch.double, generator=rng)
        points[0, :, 1] = points[0, :, 0]
        other = torch.randn(256, 2, dtype=torch.double, generator=rng)
        p = torch.linspace(0, 1, len(points), dtype=torch.double)
        for target in (other, points[:, :, 0], points[:, :, 1]):
            base = weighted(points, target, .5)
            self.assertTrue((weighted(points, target, protect(p)) <= 1.1*base+1e-12).all())
        self.assertTrue(torch.all(protect(p, 0) == .5))

    def test_gate(self):
        base = dict(total=1., rare=1.)
        self.assertFalse(acceptable(dict(total=.90, rare=1.11), base, .02))
        self.assertFalse(acceptable(dict(total=.99, rare=1.05), base, .02))
        self.assertTrue(acceptable(dict(total=.99, rare=1.05), base, None))
        self.assertFalse(acceptable(dict(total=1.02), dict(total=1.), None))
