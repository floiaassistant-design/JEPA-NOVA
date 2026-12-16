import unittest

import torch

from compact_turn import paired
from frequency_noise import diagnostic, perturb


class FrequencyTests(unittest.TestCase):
    def test_noise_is_paired(self):
        pair = paired(128, 12)
        a, b = perturb(pair, 12, 0)
        c, d = perturb(pair, 12, 1)
        self.assertTrue(torch.equal(a[:, :, :3], c[:, :, :3]))
        self.assertTrue(torch.equal(b[:, :, :3], d[:, :, :3]))
        self.assertTrue(torch.equal(b, pair[1]) and torch.equal(c, pair[0]))
        torch.testing.assert_close(a-c, d-b)
        self.assertGreater((a-c).abs().sum().item(), 0)

    def test_diagnostic_order(self):
        pair = paired(128, 21)
        points = torch.stack([x[:, 0, 3] for x in pair], -1)
        report = diagnostic(points, pair)
        self.assertEqual(report['nearest'], [0., 0.])
        self.assertEqual(report, diagnostic(points.flip(-1), pair))

    def test_strictly_past(self):
        from online_mass import causal_mass
        points = torch.tensor([[[0., 2.], [0., 0.]]]).repeat(80, 1, 1)
        y = torch.zeros(80, 2)
        a = causal_mass(points, y, 64)
        y[5, 0] = 2.
        b = causal_mass(points, y, 64)
        self.assertTrue(torch.equal(a[:6], b[:6]))
        self.assertLess(b[6], a[6])
        self.assertTrue(torch.equal(a[70:], b[70:]))
        self.assertEqual(a[0].item(), .5)
        torch.testing.assert_close(causal_mass(points.flip(-1), y, 64), 1-b)
