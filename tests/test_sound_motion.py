import unittest

import torch

from sound_holdout import frozen_losses
from sound_motion import amplitude, augment


class SoundTests(unittest.TestCase):
    def test_strict_end_and_silence(self):
        samples = torch.zeros(400)
        samples[200:240] = 1.
        ends = torch.tensor([200, 240, 400])
        torch.testing.assert_close(amplitude(samples, ends, 1000), torch.tensor([0., 1., -1.]))
        with self.assertRaises(ValueError):
            amplitude(samples, torch.tensor([199]), 1000)

    def test_delayed_sample_is_past_only(self):
        samples = torch.rand(3000, generator=torch.Generator().manual_seed(7))
        ends = torch.tensor([1600, 1700])
        earlier = amplitude(samples, ends-1000, 1000)
        samples[700:] = 0.
        torch.testing.assert_close(amplitude(samples, ends-1000, 1000), earlier)

    def test_augmentation(self):
        x = torch.randn(3, 5, 10)
        y = augment(x, torch.tensor([1., 0., -1.]))
        torch.testing.assert_close(y[:, :, :10], x)
        self.assertFalse(y[1, :, 10:].any())
        torch.testing.assert_close(y[2, :, 10:], -x[2, :, [4, 9]])

    def test_probe_excludes_gap_and_does_not_adapt(self):
        x = torch.ones(24, 2, 1)
        y = torch.ones(24, 2)
        train = torch.arange(24) < 18
        test = torch.arange(24) >= 20
        y[18:20] = 100
        y[20:] = 0
        prefix, error = frozen_losses(x, y, train, test)
        self.assertEqual(len(prefix), 2)
        self.assertAlmostEqual(error, (1/1.001)**2, places=5)

    def test_audio_aligned_with_cut_indices(self):
        from sound_rates import evaluate
        from unittest.mock import patch
        frames = torch.zeros(224, 1, 24, 32)
        keep = torch.arange(222) >= 29
        audio = torch.zeros(int(keep.sum()))
        videos = {"nasa_13013.mp4": (frames, keep, audio, audio)}
        def fake_rates(x, y, flags):
            self.assertEqual(len(flags), len(y)+1)
            if flags.any():
                self.assertEqual(flags.nonzero().flatten().tolist(), [201-29])
            return {"weighted": torch.zeros(len(y))}, 0.
        batch = torch.ones(222, 2, 10), torch.zeros(222, 2), 0.
        with patch("sound_rates.features", return_value=batch), patch("sound_rates.rates", fake_rates):
            r = evaluate(None, videos, 0, 1, manual=True)
            self.assertEqual(r["nasa_13013.mp4"]["alerts"], [202])
            self.assertFalse(evaluate(None, videos, 0, 1)["nasa_13013.mp4"]["alerts"])
