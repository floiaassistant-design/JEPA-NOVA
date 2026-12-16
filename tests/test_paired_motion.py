import unittest

import torch

from paired_motion import paired, response
from moment_transfer import Transfer


class PairedTests(unittest.TestCase):
    def test_interventions(self):
        audio, x, changed, direction, sign = paired(1)
        slow, fast = x.chunk(2)
        torch.testing.assert_close(slow[:, 1], fast[:, 1])
        torch.testing.assert_close(*audio.chunk(2))
        torch.testing.assert_close(*direction.chunk(2))
        torch.testing.assert_close(*sign.chunk(2))
        torch.testing.assert_close((changed-x).sum((2, 3)), .45*sign[:, None].expand(-1, 3))
        self.assertTrue(torch.equal(x.flatten(2).argmax(2), changed.flatten(2).argmax(2)))

    def test_fixed_cache(self):
        m = Transfer("frozen")
        x = torch.rand(3, 3, 6, 12)
        z = m.features(x)
        self.assertFalse(z.requires_grad)
        torch.testing.assert_close(m(x), m(z))

    def test_zero_effect_fails(self):
        self.assertEqual(response(torch.zeros(4), 1.), dict(correct=0., nrmse=1.))
