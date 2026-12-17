import unittest

import torch

from adaptive_mass import delays, switch


class SwitchTest(unittest.TestCase):
    def test_persistence_duration_and_prefix(self):
        a, b = [.6]*80, [.4]*80
        p, alerts, used = switch(a, b, 4)
        self.assertEqual(alerts, [3, 38, 73])
        self.assertEqual(used, 71)
        self.assertEqual(p[2:4].tolist(), [.4, .6])
        self.assertEqual(p[34:36].tolist(), [.6, .4])
        changed = switch(a[:36]+b[36:], b, 4)[0]
        self.assertTrue(torch.equal(p[:36], changed[:36]))

    def test_agreement_resets_and_fallback(self):
        a, b = [.6, .4, .6], [.4]*3
        self.assertEqual(switch(a, b, 2)[1], [])
        self.assertEqual(switch(a, b, 0)[0].tolist(), b)

    def test_delay_boundaries(self):
        rates = torch.tensor([.2, .8, .2]).repeat_interleave(128)
        self.assertEqual(delays([127, 191, 320], rates), [63, None])
