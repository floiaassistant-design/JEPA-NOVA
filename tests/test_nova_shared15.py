import unittest

import numpy as np

from nova_dual15 import evaluate as dual_score, forecast, train_dual
from nova_past15 import evaluate as reference
from nova_shared15 import evaluate, sample


class SharedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = train_dual(56)
        cls.limits = dict(short=1., long=1., union=.5)
        cls.data = sample(56, 12, 8, .5, 1., cls.limits, cls.models[0][0], (163, 164))

    def test_symmetric(self):
        views, *rest = self.data
        a = evaluate(self.data, self.models[0])
        b = evaluate((views[::-1], *rest), self.models[0])
        self.assertEqual(a, b)
        self.assertEqual(a["shared"][1], a["cross"][1])
        same = evaluate(([views[0], views[0]], *rest), self.models[0])
        self.assertEqual(same["shared"], same["cross"])

    def test_paired_reference(self):
        views, *rest = self.data
        row = dual_score((views[:1], *rest), self.models)
        ref = reference(56, 12, 8, .5, 1., .9, self.limits, self.models[0])
        for key, old in (("fused", "checked"), ("sensor", "sensor_own")):
            for metric in ("latent", "physical"):
                self.assertAlmostEqual(row[key][metric], ref[old][metric], places=12)
        self.assertEqual(row["fused"]["physical"], row["dual"]["physical"])

    def test_one_view(self):
        views, sensors, pos, truth, target = self.data
        z, center, speed = views[0]
        out = forecast(z, speed, sensors, self.models)
        np.testing.assert_array_equal(out["fused"][1], out["dual"][1])
        self.assertFalse(np.allclose(out["dual"][2], out["dual"][1]))
        self.assertEqual(out["dual"][0].shape, target.shape)
