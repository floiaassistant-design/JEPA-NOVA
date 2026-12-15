import unittest

import torch

from cut_history import detection, detectors


class CutHistoryTests(unittest.TestCase):
    def test_strict_prefix(self):
        frames = torch.rand(40, 1, 24, 32, generator=torch.Generator().manual_seed(7))
        for k, v in detectors(frames[:16]).items():
            torch.testing.assert_close(v, detectors(frames)[k][:15])

    def test_motion_before_cut(self):
        frames = torch.zeros(16, 1, 2, 2)
        frames[10] = .07
        frames[11:] = .27
        rows = detection(frames, [11])
        self.assertEqual(rows["previous"]["missed"], [11])
        self.assertEqual(rows["robust"]["indices"], [11])

    def test_uniform_motion(self):
        frames = (torch.arange(9)*.1).view(-1, 1, 1, 1)
        self.assertFalse(detectors(frames)["robust"].any())
        self.assertTrue(detectors(frames)["absolute"].all())
        with self.assertRaises(ValueError):
            detectors(frames[:1])

    def test_spatial_coverage(self):
        frames = torch.zeros(4, 1, 24, 32)
        frames[2, :, :8] = 1.
        frames[3] = 1.
        masks = detectors(frames, spatial=True)
        self.assertEqual(masks["hybrid"].tolist(), [False, False, True])
        self.assertEqual(masks["absolute"].tolist(), [False, True, True])

    def test_motion_compensation(self):
        from cut_similarity import similarity
        x = torch.rand(1, 24, 32, generator=torch.Generator().manual_seed(4))
        frames = torch.stack((x, x.roll(2, dims=-1), 1-x.roll(2, dims=-1)))
        candidates = torch.tensor([True, True])
        self.assertEqual(similarity(frames, candidates, 2).tolist(), [False, True])
        self.assertEqual(similarity(frames, candidates, 0).tolist(), [True, True])
        self.assertFalse(similarity(frames, ~candidates, 2).any())
