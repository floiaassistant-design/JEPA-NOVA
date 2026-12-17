import unittest

import torch

from nova_sync14 import ARMS, N, SEEDS, controls, inputs, scene, stats


class SynchronyTest(unittest.TestCase):
    def test_isolation(self):
        past, future, dest = scene(42, 64, .35)
        before = {arm: inputs(past, arm) for arm in ARMS}
        future.zero_()
        dest.zero_()
        for arm in ARMS:
            torch.testing.assert_close(before[arm], inputs(past, arm))
        past[2][:, N:] += 1
        for arm in ('late', 'visual'):
            torch.testing.assert_close(before[arm], inputs(past, arm))
        self.assertFalse(torch.equal(before['product'], inputs(past, 'product')))
        self.assertFalse(before['sound'][:, :2*N].any())
        self.assertFalse(before['visual'][:, 2*N:].any())

    def test_oracle_and_splits(self):
        past, _, dest = scene(1, 128, 0.)
        self.assertEqual(controls(past, dest)['analytic'], 1.)
        self.assertEqual(controls(past, dest)['persistence'], 0.)
        self.assertEqual(len({s+d for s in SEEDS for d in (0, 100, 200)}), 15)
        self.assertEqual(stats(torch.ones(8, 6))['rank'], 0.)
        self.assertTrue(torch.equal(scene(1, 128, 0.)[2], dest))
