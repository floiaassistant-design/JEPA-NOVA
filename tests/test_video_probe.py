import unittest

import torch

from video_probe import prepare


class ProbeTest(unittest.TestCase):
    def test_order_and_shape(self):
        frames = torch.arange(8, dtype=torch.uint8)[:, None, None, None].expand(8, 4, 6, 3)
        x = prepare(frames)
        self.assertEqual(tuple(x.shape), (1, 3, 8, 384, 384))
        self.assertTrue((x[0, 0, :, 0, 0].diff() > 0).all())
        with self.assertRaises(ValueError):
            prepare(frames[:7])
