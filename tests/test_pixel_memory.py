import unittest

import torch

from identity_crossing import Motion
from pixel_association import render as original
from pixel_memory import appearance, evaluate, render


class PixelMemoryTests(unittest.TestCase):
    def test_motion_input_unchanged(self):
        for near in (False, True):
            frames, _, idx = render(32, 27, near)
            old, target = original(32, 27, near)
            self.assertTrue(torch.equal(frames, old))
            self.assertTrue(torch.equal(idx[:, :, 0], target))

    def test_order_and_constant(self):
        colors = torch.rand(12, 3, 2, 3)
        swapped = colors.clone()
        swapped[:, 2] = colors[:, 2].flip(1)
        torch.testing.assert_close(appearance(swapped), appearance(colors)[:, [1, 0, 3, 2]])
        self.assertEqual(appearance(torch.zeros_like(colors)).sum().item(), 0.)

    def test_missing_detection_counts_as_failure(self):
        frames, rgb, idx = render(32, 99, False)
        frames[:, 1].zero_()
        row = evaluate(Motion(), frames, rgb, idx)
        self.assertEqual(row['detection_errors']+row['fused_pixels'], 32)
        self.assertEqual(row['scores']['fused']['total'], 0.)

    def test_bounded_cue(self):
        from pixel_memory import bound
        cost = torch.tensor([[2., 4., 6., 8.], [1., 1., 1., 1.]])
        scaled = bound(cost)
        self.assertTrue(torch.isfinite(scaled).all())
        self.assertEqual(scaled.max().item(), 1.)
        torch.testing.assert_close(scaled[1], torch.zeros(4))
        torch.testing.assert_close(scaled, bound(cost+5))
