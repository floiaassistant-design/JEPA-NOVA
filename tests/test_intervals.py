import unittest

import torch

from acoustic import N, Predictor, heights, spectrum, tones, trial
from intervals import CLOSE, PAIRS, probe


class IntervalTests(unittest.TestCase):
    def test_outside_training_range(self):
        for low, high in PAIRS + CLOSE:
            self.assertLess(low, high)
            self.assertTrue(high < 500 or low > 1250)

    def test_centering_removes_offset(self):
        x = torch.eye(33)[[1, 3, 14, 16]].reshape(2, 2, 33)
        for mode in ("delta", "peak", "fine"):
            values = heights(x, mode)
            torch.testing.assert_close(values, torch.tensor([[-1., 1.], [-1., 1.]]))
            torch.testing.assert_close(heights(x.flip(1), mode), -values)

    def test_peak_units_and_ties(self):
        for mode in ("fine", "peak"):
            raw = tones(4, torch.Generator().manual_seed(7), noise=0.)
            values = heights(spectrum(raw, mode), mode)
            torch.testing.assert_close(values, torch.tensor([[-3., 3.]] * 4))
        raw = tones(4, torch.Generator().manual_seed(7), CLOSE[1], 0.)
        self.assertTrue((heights(spectrum(raw), "peak") == 0).all())
        self.assertTrue((heights(spectrum(raw, "fine"), "fine")[:, 1] > 0).all())

    def test_axis_does_not_reveal_direction(self):
        a = torch.arange(4)
        image = torch.eye(N)[:4]
        for mode in ("delta", "peak", "fine"):
            model = Predictor(True)
            audio = spectrum(tones(4, torch.Generator().manual_seed(8)), mode)
            x, _ = model(image, a, audio, mode)
            y, _ = model(image, a ^ 1, audio, mode)
            torch.testing.assert_close(x, y)
            report = trial(275, mode, 2, probe)
            self.assertEqual(len(report["conditions"]), 8)
            self.assertEqual(report["parameters"], 1288)
