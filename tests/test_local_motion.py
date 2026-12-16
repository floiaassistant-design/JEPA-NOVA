import unittest
import torch

from local_motion import local_motion, visual_windows, block_features


class LocalMotionTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.rand((3, 1, 24, 32), generator=torch.Generator().manual_seed(73))

    def test_static(self):
        raw, aligned, shifts = local_motion(self.x, self.x)
        self.assertTrue(torch.equal(raw, aligned))
        self.assertEqual(aligned.abs().sum().item(), 0.)
        self.assertEqual(shifts.abs().sum().item(), 0)

    def test_translation(self):
        y = torch.roll(self.x, (1, -2), (-2, -1))
        raw, aligned, shifts = local_motion(self.x, y)
        self.assertTrue(torch.equal(shifts, torch.tensor([[-1, 2]]).repeat(3, 1)))
        self.assertGreater(raw[:, 0].mean().item(), .1)
        self.assertEqual(aligned[:, 0].sum().item(), 0.)

    def test_local_change(self):
        y = self.x.clone()
        y[:, :, 6:10, 6:10] = 1-y[:, :, 6:10, 6:10]
        raw, aligned, shifts = local_motion(self.x, y)
        self.assertEqual(shifts.abs().sum().item(), 0)
        self.assertTrue(torch.equal(raw, aligned))
        self.assertTrue(torch.all(aligned[:, 1] > .99))

    def test_local_change_with_camera_motion(self):
        y = torch.roll(self.x, (1, -2), (-2, -1))
        y[:, :, 6:10, 6:10] = 1-y[:, :, 6:10, 6:10]
        raw, aligned, shifts = local_motion(self.x, y)
        self.assertTrue(torch.equal(shifts, torch.tensor([[-1, 2]]).repeat(3, 1)))
        self.assertTrue(torch.all(aligned[:, 1] > .99))
        self.assertTrue(torch.all(aligned[:, 0] > .1))

    def test_concentration(self):
        uniform = torch.ones(1, 1, 20, 28)
        localized = torch.zeros_like(uniform)
        localized[:, :, :4, :4] = 1
        self.assertAlmostEqual(block_features(uniform)[0, 1].item(), 1/35)
        self.assertEqual(block_features(localized)[0, 1].item(), 1.)

    def test_prefix_independence(self):
        raw, aligned, shifts = local_motion(self.x[:-1], self.x[1:])
        a, b, c = local_motion(self.x[:1], self.x[1:2])
        self.assertTrue(torch.equal(raw[:1], a))
        self.assertTrue(torch.equal(aligned[:1], b))
        self.assertTrue(torch.equal(shifts[:1], c))

    def test_delayed_visual_window(self):
        t = torch.arange(20, dtype=torch.float64)/4
        v = torch.arange(20, dtype=torch.float32)[:, None]
        p = torch.tensor([3.], dtype=torch.float64)
        self.assertEqual(visual_windows(v, t, p).tolist(), [[11., 12.]])
        self.assertEqual(visual_windows(v, t, p, 1.).tolist(), [[7., 8.]])
        with self.assertRaises(ValueError):
            visual_windows(v, t, p, -1.)

    def test_shape_guard(self):
        with self.assertRaises(ValueError):
            local_motion(self.x[:, :, :8], self.x[:, :, :8])
