import unittest

import torch

from acoustic import N, Predictor, heights, spectrum, trial
from harmonics import select_peak, probe as harmonic_probe
from routing import continuous, probe


class RoutingTests(unittest.TestCase):
    def test_constant_magnitude_and_tie(self):
        audio = torch.eye(257)[[10, 11, 80, 32, 7, 7]].reshape(3, 2, -1)
        expected = torch.tensor([[-3., 3.], [3., -3.], [0., 0.]])
        torch.testing.assert_close(heights(audio, "fixed"), expected)
        torch.testing.assert_close(heights(audio.flip(1), "fixed"), -expected)

    def test_direction_hidden(self):
        model = Predictor(True)
        a = torch.arange(4)
        audio = spectrum(continuous(4, 9, True, 0.1), "fixed")
        x, _ = model(torch.eye(N)[:4], a, audio, "fixed")
        y, _ = model(torch.eye(N)[:4], a ^ 1, audio, "fixed")
        torch.testing.assert_close(x, y)

    def test_paired_frequencies_and_nyquist(self):
        _, pure = continuous(128, 5, False, 0.1, return_freq=True)
        for h in (2, 3):
            _, freq = continuous(128, 5, True, 0.4, h, True)
            self.assertTrue((freq * h < 4000).all())
            self.assertTrue(((freq.diff() >= 20) & (freq.diff() <= 180)).all())
            if h == 2:
                torch.testing.assert_close(pure, freq)

    def test_lower_peak_threshold_and_reversal(self):
        x = torch.zeros(1, 2, 257)
        x[:, :, 80] = 1
        x[0, :, 41] = torch.tensor([0.39, 0.41])
        self.assertEqual(select_peak(x).tolist(), [[80, 41]])
        torch.testing.assert_close(select_peak(x.flip(1)), select_peak(x).flip(1))

    def test_effect_of_magnitude_with_frozen_weights(self):
        for callback, count in ((probe, 12), (harmonic_probe, 6)):
            r = trial(275, "fine", 2, callback)
            self.assertEqual(len(r["conditions"]), count)
            self.assertEqual(r["parameters"], 1288)
            for c in r["conditions"]:
                self.assertTrue(0 <= c["fixed"]["accuracy"] <= 1)
