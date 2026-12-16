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
