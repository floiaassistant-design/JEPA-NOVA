import unittest

import torch

from oracle_mass import ceiling, fit
from rare_future import weighted


class OracleTest(unittest.TestCase):
    def test_exact_endpoints(self):
        points = torch.eye(2, dtype=torch.double).unsqueeze(0)
        a, b = points.unbind(-1)
        for rate in (.15, .30, .5, .70, .85):
            fitted = fit(points, a, b, rate)
            self.assertAlmostEqual(fitted['free'], rate)
            rare = a if rate < .5 else b
            base = weighted(points, rare, .5).item()
            for key, budget in [('avg9', .09), ('avg10', .10), ('bound', .10)]:
                loss = weighted(points, rare, fitted[key]).item()
                self.assertLessEqual(loss, base*(1+budget)+1e-12)
            p = fitted['bound']
            loss = rate*weighted(points, a, p)+(1-rate)*weighted(points, b, p)
            limit = ceiling(points, a, b, torch.tensor([rate], dtype=torch.double), base)
            self.assertLessEqual(1-loss.item()/base, limit+1e-12)

    def test_collapsed(self):
        points = torch.zeros(3, 2, 2)
        a, b = points.unbind(-1)
        self.assertEqual(set(fit(points, a, b, .85).values()), {.5})
