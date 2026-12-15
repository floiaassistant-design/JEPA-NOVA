from contrast import contrast
import unittest

import torch

from scenes import metrics, predict, scenes, shift
from stillness import detect


class SceneTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(7)
        self.groups = [torch.rand(8, 8, 8, generator=rng) for _ in range(2)]

    def test_gallery_and_clean_future(self):
        x, y, gallery, order, action, clean, target = scenes(self.groups, 425, 0., .6, 32)
        torch.testing.assert_close(order.sort(1).values, torch.arange(8).expand(32, -1))
        torch.testing.assert_close(y, clean)
        torch.testing.assert_close(gallery[order == action[:, None]], target)
        extrapolated = y + shift(y-x)[torch.arange(32), action]
        torch.testing.assert_close(extrapolated, target)
        score = metrics(target, gallery.flatten(2), order, action, (clean-target).abs()<1e-7, target)
        self.assertEqual(score["joint"], 1.)
        self.assertEqual(score["static_mse"], 0.)
        self.assertEqual(score["moving_mse"], 0.)

    def test_noise_does_not_change_truth(self):
        a = scenes(self.groups, 425, 0., .6, 16)
        b = scenes(self.groups, 425, .2, .6, 16)
        for i in range(3, 7):
            torch.testing.assert_close(a[i], b[i])
        self.assertFalse(torch.equal(a[0], b[0]))

    def test_motion_and_stillness(self):
        x = torch.zeros(4, 1, 24, 24)
        x[:, :, 10:13, 10:13] = 1.
        y = shift(x)[torch.arange(4), torch.arange(4)]
        self.assertTrue(detect(x, y).all())
        self.assertFalse(detect(y, y).any())
        self.assertTrue(contrast(x, y).all())
        self.assertFalse(contrast(y, y).any())
        future = shift(y)[torch.arange(4), torch.arange(4)]
        torch.testing.assert_close(predict(shift, x, y)["local"], future)
