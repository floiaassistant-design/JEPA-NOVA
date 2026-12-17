import unittest

import torch

from rhythm_hits import features


class RhythmTest(unittest.TestCase):
    def test_prefix_and_guard(self):
        rms = torch.rand(200, generator=torch.Generator().manual_seed(7))
        changed = rms.clone()
        changed[97:] = 10
        a, b = features(rms, 10), features(changed, 10)
        for key in a:
            torch.testing.assert_close(a[key][0], b[key][0])
        torch.testing.assert_close(a['audio'][0], rms[87:97].double().log())

    def test_period(self):
        rms = torch.zeros(150)
        rms[[23, 43, 63, 83]] = 1
        row = features(rms, 1)['rhythm'][0]
        self.assertEqual(row[-4:].tolist(), [.32, .4, 0., 1.])
        self.assertEqual(features(torch.zeros(100), 1)['rhythm'][0, -1].item(), 0.)
