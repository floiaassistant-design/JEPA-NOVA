import unittest

import torch

from clips import clips, extrapolate, shift
from handwriting import MOVES, pick, render, trial
from smoothing import Smooth


class HandwritingTests(unittest.TestCase):
    def test_exact_direction_without_action(self):
        patches = torch.ones(4, 8, 8)
        xy = torch.full((4, 2), 8)
        rng = torch.Generator().manual_seed(7)
        first = render(patches, xy - MOVES, 0, rng)
        middle = render(patches, xy, 0, rng)
        action, pred, fused, _ = extrapolate(shift, first, middle)
        self.assertEqual(action.tolist(), list(range(4)))
        torch.testing.assert_close(pred, render(patches, xy + MOVES, 0, rng))
        torch.testing.assert_close(fused, pred)

    def test_no_wrap(self):
        image = torch.zeros(1, 1, 24, 24)
        image[..., -1] = 1
        self.assertEqual(shift(image)[:, 0].sum().item(), 0)

    def test_gallery_and_ties(self):
        groups = [torch.rand(8, 8, 8) for _ in range(2)]
        _, _, gallery, order, action = clips(groups, 420, 0, 16)
        self.assertEqual(gallery.shape, (128, 1, 24, 24))
        self.assertTrue((order.sort(1).values == torch.arange(8)).all())
        scores = pick(torch.zeros(16, 1), torch.zeros(16, 8, 1), order, action)
        self.assertEqual(scores, dict(joint=0.125, direction=0.25, drawing=0.5))

    def test_cpu_smoke_without_dataset_dependency(self):
        groups = [torch.rand(8, 8, 8) for _ in range(2)]
        for mode, count in (("spatial", 240), ("pixels", 196), ("dense", 22528)):
            result = trial(torch.rand(16, 8, 8), groups, 0, mode, steps=1, noises=(0.05,))
            self.assertEqual(result["parameters"], count)
            self.assertTrue(0 <= result["results"][0]["score"]["joint"] <= 1)

    def test_smoothing_uses_no_future_frames(self):
        image = torch.zeros(1, 1, 24, 24)
        image[..., 8:16, 8:16] = 1
        model = Smooth(0.15)
        encoded = model.encode(image)
        torch.testing.assert_close(encoded.norm(), torch.tensor(1.))
        torch.testing.assert_close(model.encode(torch.cat((image, image * 0)))[0], encoded[0])
