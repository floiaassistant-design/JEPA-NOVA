import math
import unittest

import torch

from agreement import inferred
from hypotheses import close, independent, timbre
from period import notes
from residual import original, remove_tone, residual


class HypothesesTests(unittest.TestCase):
    def test_intervals_and_timbre_switch(self):
        for jump in (False, True):
            x, freq, _ = notes(305, (2, 3), 0.1, jump=jump)
            y, _, _ = notes(305, (0, 2, 3), 0.1, jump=jump)
            z, f, _ = notes(305, (2, 3), 0.1, jump=jump, switch=True)
            torch.testing.assert_close(freq, f)
            self.assertTrue((3 * f < 4000).all())
            self.assertTrue(((f[:, 1] > 2 * f[:, 0]) == jump).all())
            unchanged = (z == x).all(-1)
            self.assertTrue((unchanged.sum(1) == 1).all())
            self.assertTrue(((z == y).all(-1) == ~unchanged).all())
            self.assertTrue(unchanged[:, 0].any() and unchanged[:, 1].any())

    def test_symmetry_silence_and_gain(self):
        raw, _, _ = notes(308, (0, 2, 3), 0.4, n=16, switch=True)
        for reader in (inferred, independent, close, timbre, original, residual):
            f = reader(raw)
            torch.testing.assert_close(reader(raw.flip(1) * 0.5), f.flip(1))
            self.assertTrue(torch.isfinite(reader(torch.zeros_like(raw))).all())

    def test_projection(self):
        t = 2 * math.pi * torch.arange(64) / 8000
        tone = (1000 * t + 0.7).sin()
        other = (1500 * t).cos()
        projected = remove_tone(tone + 0.2 * other, torch.tensor(32.))
        torch.testing.assert_close(projected, 0.2 * other, atol=1e-5, rtol=0.)
        self.assertAlmostEqual(residual(tone + 0.2 * other).item(), 500, delta=5)

    def test_no_context_for_single_note_methods(self):
        raw, _, _ = notes(310, (2, 3), 0.1, n=20)
        changed = raw.clone()
        changed[:, 1] = raw[:, 1].roll(1, 0)
        for reader in (inferred, independent, original, residual):
            torch.testing.assert_close(reader(raw)[:, 0], reader(changed)[:, 0])

    def test_transfer_controls(self):
        from transfer_audio import conditions
        rows = list(conditions(315, 32))
        self.assertEqual(len(rows), 8)
        f = rows[0][-1]
        self.assertTrue((4 * f < 4000).all())
        noise = rows[1][3] - rows[0][3]
        for low, high in zip(rows[::2], rows[1::2]):
            torch.testing.assert_close(low[-1], f)
            torch.testing.assert_close(high[-1], f)
            torch.testing.assert_close(high[3] - low[3], noise)
        self.assertFalse(torch.equal(rows[2][3], rows[4][3]))

    def test_corrected_threshold(self):
        from residual import corrected, fourth
        t = 2 * math.pi * torch.arange(64) / 8000
        pure = (1000 * t).sin()
        x = pure + 0.3 * (1500 * t).sin()
        for reader in (corrected, fourth):
            self.assertAlmostEqual(reader(pure).item(), 1000, delta=5)
            self.assertAlmostEqual(reader(x).item(), 500, delta=5)
            torch.testing.assert_close(reader(0.25 * x), reader(x))
