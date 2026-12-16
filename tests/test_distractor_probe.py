import unittest

import torch

from distractor_probe import Local, data, geometry, local_correlation


class LocalTests(unittest.TestCase):
    def test_interventions(self):
        r = data(2, 99, 20, (2, 3))
        base = geometry(r["vision"])
        torch.testing.assert_close(base[:, 0], r["direction"].float())
        torch.testing.assert_close(geometry(r["reverse"])[:, 1], -base[:, 1])
        torch.testing.assert_close(geometry(r["nuisance"]), base)
        self.assertEqual(set(base[:, 2].tolist()), {2., 3.})
        for key in ("reverse", "nuisance"):
            torch.testing.assert_close(r[key][:, 1], r["vision"][:, 1])
        self.assertTrue(((r["vision"] > .5).sum((2, 3)) == 2).all())

    def test_zero_boundary(self):
        z = torch.zeros(1, 3, 6, 16, 1)
        z[0, 0, 0, 15] = 1
        z[0, 1, 0, 0] = 1
        self.assertEqual(local_correlation(z).abs().sum().item(), 0.)
        z[0, 2, 0, 3] = 1
        self.assertEqual(local_correlation(z)[0, 3].item(), .5)

    def test_blank_and_cache(self):
        m = Local(True)
        x = torch.zeros(2, 3, 6, 16)
        f = m.features(x)
        self.assertTrue(torch.isfinite(f).all())
        self.assertFalse(f.requires_grad)
        torch.testing.assert_close(m(x), m(f))
