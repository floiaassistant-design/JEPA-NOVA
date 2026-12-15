import unittest

import torch

from acoustic import heights, spectrum, tones
from agreement import compact, full, inferred
from period import encode_order, notes, periodic


class PeriodTests(unittest.TestCase):
    def test_paired_timbres(self):
        clean, freq, amp = notes(290, (), 0.)
        noisy, _, _ = notes(290, (), 0.4)
        for h in [(2,), (3,), (2, 3), (0, 2, 3)]:
            x, f, a = notes(290, h, 0.)
            y, _, _ = notes(290, h, 0.4)
            torch.testing.assert_close(freq, f)
            torch.testing.assert_close(amp, a)
            torch.testing.assert_close(y - x, noisy - clean)
            self.assertTrue((3 * f < 4000).all())
            self.assertFalse(torch.equal(x, clean))

    def test_sign_and_ties(self):
        x = torch.tensor([[300., 301.], [700., 500.], [900., 900.]])
        code = heights(encode_order(x), "fixed").reshape(3, 4, 2)
        expected = torch.tensor([[-3., 3.], [3., -3.], [0., 0.]])
        torch.testing.assert_close(code[:, 0], expected)
        torch.testing.assert_close(code[:, 1], -expected)
        torch.testing.assert_close(code[:, :2], code[:, 2:])

    def test_known_periods_and_gain(self):
        x = tones(4, torch.Generator().manual_seed(7), (500., 1000.), 0.)
        for reader in (periodic, compact, full, inferred):
            f = reader(x)
            torch.testing.assert_close(f, torch.tensor([[500., 1000.]] * 4), atol=5., rtol=0.)
            torch.testing.assert_close(reader(x.flip(1) * 0.5), f.flip(1))
            self.assertTrue(torch.isfinite(reader(torch.zeros_like(x))).all())

    def test_dominant_partial(self):
        t = 2 * torch.pi * torch.arange(64) / 8000
        for h in (2, 3):
            x = (500 * t).sin() + 1.8 * (h * 500 * t).sin()
            self.assertEqual(spectrum(x, "fine").argmax().item(), 32 * h)
            # E3i moves the anchor toward the neighboring bin on this example.
            if h == 2:
                self.assertEqual(compact(x).item(), 468.75)
                self.assertEqual(full(x).item(), 484.375)
            self.assertEqual(inferred(x).item(), 500.)

    def test_missing_fundamental(self):
        t = 2 * torch.pi * torch.arange(64) / 8000
        for strength in (0.7, 1.4):
            x = (1000 * t).sin() + strength * (1500 * t).sin()
            self.assertEqual(inferred(x).item(), 500.)
        self.assertEqual(inferred((1000 * t).sin()).item(), 1000.)
