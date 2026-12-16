import unittest

import torch

from audio_innovation_probe import magnitude


class MagnitudeTests(unittest.TestCase):
    def test_only_latest_window(self):
        audio = torch.arange(30.).view(2, 15)
        delta = torch.tensor([1., -2., 3., 0., -5.])
        data = dict(audio=audio, target=audio[:, :5]+delta)
        out = magnitude(data)
        torch.testing.assert_close(out["target"], delta.abs().expand(2, 5))
        torch.testing.assert_close(data["target"], audio[:, :5]+delta)
        self.assertIs(out["audio"], audio)

    def test_common_offset(self):
        a = torch.ones(3, 15)
        y = torch.zeros(3, 5)
        torch.testing.assert_close(magnitude(dict(audio=a, target=y))["target"],
                                   magnitude(dict(audio=a+7, target=y+7))["target"])
