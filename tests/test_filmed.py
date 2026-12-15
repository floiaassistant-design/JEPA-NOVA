import unittest

import torch

from filmed import past_gain, score
from handwriting import Visual


class FilmTests(unittest.TestCase):
    def test_only_completed_forecasts(self):
        step = torch.ones(8, 1, 2, 2)
        truth = step * .5
        gain = past_gain(step, truth, 3)
        torch.testing.assert_close(gain, torch.tensor([0., 0., 0., .5, .5, .5, .5, .5]))
        truth[2:] = 10
        torch.testing.assert_close(past_gain(step, truth, 3)[:5], gain[:5])
        self.assertEqual(past_gain(step, truth, 3)[-1], 1.)
        self.assertFalse(past_gain(step, -truth, 1).any())
        self.assertFalse(past_gain(step*0, truth, 1).any())

    def test_unchanged_rectangular_clip(self):
        frames = torch.ones(11, 1, 24, 56)
        model = Visual("spatial")
        row = score(model, frames, 3, controls=True)
        self.assertEqual(row["count"], 5)
        self.assertEqual(max(row["mse"].values()), 0.)
        with self.assertRaises(ValueError):
            score(model, frames, 6)
