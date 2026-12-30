import unittest

import numpy as np

from nova_direct15 import forecast, train_direct
from nova_transfer15 import ARMS, assess, heads, observe, scores


class TransferTests(unittest.TestCase):
    def test_matched_noise(self):
        pos = np.zeros((8, 2))
        encoder = np.zeros(144), np.eye(144, 12)
        def latent(s):
            return observe(pos, encoder, np.random.default_rng(42), s)[0]
        np.testing.assert_allclose(latent(.50)-latent(0), 5*(latent(.10)-latent(0)))

    def test_heads_and_masks(self):
        models = train_direct(3)
        rng = np.random.default_rng(17)
        inputs = [rng.normal(size=(96, k)) for k in (12, 2, 2)]
        expected = forecast(*inputs, models, [3, 166, 10])
        funcs = heads(models)
        mask = np.arange(96) < 27
        result = scores(funcs, inputs, np.zeros((96, 12)), mask)
        for k in ARMS:
            np.testing.assert_allclose(funcs[k](*inputs), expected[k])
            row = result[k]
            self.assertAlmostEqual(row["all"], (27*row["turn"]+69*row["straight"])/96)

    def test_cost_and_turn_gate(self):
        cell = {k: dict(all=1., turn=1., straight=1., rank=8) for k in ARMS}
        cell["direct"].update(all=.98, turn=1.03)
        _, failures = assess({"x": [cell]}, dict(direct=2.1, sensor=1.))
        self.assertEqual(failures, ["x:sensor:turn", "x:fused:turn", "cost"])
