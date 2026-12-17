import unittest
import torch
from nova_lag14 import (SEEDS, REGIMES, ARMS, scene, correlations,
                        inputs, analytic, decode)

class VariableLagTest(unittest.TestCase):
    def test_causal_indices(self):
        # Nonperiodic impulse at tick 9, audio delayed by 3.
        x = torch.zeros(1, 24)
        y = torch.zeros_like(x)
        x[:, 9] = 1
        y[:, 12] = -1
        p = (torch.zeros(1, 8), x, y)
        c = correlations(p)
        self.assertEqual(c.abs().argmax().item(), 3)
        self.assertAlmostEqual(c[0, 3].item(), -1.)
        self.assertEqual(analytic(p).item(), -1)
        self.assertEqual(inputs(p, "instant")[0, -4:].abs().sum().item(), 0.)
        self.assertEqual(inputs(p, "visual")[0, 32:].abs().sum().item(), 0.)

    def test_isolation_and_splits(self):
        p, future, dest, turn = scene(42, 64, .35)
        before = {arm: inputs(p, arm) for arm in ARMS}
        future.zero_()
        dest.zero_()
        turn.zero_()
        for arm in ARMS:
            torch.testing.assert_close(before[arm], inputs(p, arm))
        offsets = [0] + [v[0] for v in REGIMES.values()]
        self.assertEqual(len({s+d for s in SEEDS for d in offsets}), 25)

    def test_unseen_delay_and_decode(self):
        p, _, dest, turn = scene(42, 128, 0., unseen=True)
        self.assertGreater((analytic(p) == turn).float().mean().item(), .98)
        gallery = torch.eye(8)
        pred, d = decode(gallery[dest], gallery, p[0].argmax(1))
        self.assertTrue(torch.equal(pred, dest))
        self.assertTrue(torch.equal(d, turn))
