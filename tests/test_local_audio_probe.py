import unittest

import torch

from local_audio_probe import descriptors, evaluate, LAGS
from learned_vision import temporal_frames


class LocalAudioTests(unittest.TestCase):
    def test_constant_and_impulse(self):
        x = torch.zeros(2, 3, 48)
        x[1, 0, 0] = 1
        local, whole = descriptors(x)
        torch.testing.assert_close(local[0], torch.zeros(6))
        torch.testing.assert_close(local[1], torch.tensor([1., .25, 1., 0., 0., 0.]))
        self.assertAlmostEqual(whole[1, 0].item(), 1/48)

    def test_lags_do_not_use_future(self):
        frames = torch.arange(24.).view(-1, 1, 1, 1).expand(-1, 1, 24, 32)
        ends = torch.arange(1, 23)*100
        for lag in LAGS:
            x = temporal_frames(frames, ends, torch.tensor([1800-lag]), 1000)
            self.assertEqual(x.max().item(), (1800-lag)//100)

    def test_holdout_and_identical_delays(self):
        g = torch.Generator().manual_seed(307)
        data = {}
        for i, d in enumerate([1, 2, 3, 3]):
            v = torch.randn(32, 6, generator=g)
            data[f"2020-01-0{d}-{i}"] = {"audio": torch.randn(32, 15, generator=g),
                                       "target": torch.randn(32, 5, generator=g),
                                       "global": v[:, :2], **dict.fromkeys(LAGS, v)}
        report = evaluate(data)
        for k, row in report["test"].items():
            self.assertFalse(any(t[:10] == k[:10] for t in row["train"]))
            self.assertEqual(row["mse"]["0"], row["mse"]["1000"])
        self.assertFalse(report["gate"])
