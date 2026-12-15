import unittest

import torch

from clips import shift
from contrast import contrast
from damping import forecasts, fraction
from scenes import predict
from smoothing import Smooth


class DampingTests(unittest.TestCase):
    def test_silent_and_sparse(self):
        x = torch.zeros(2, 1, 24, 24)
        x[1, 0, 10, 10] = 1.
        for local in (True, False):
            f = fraction(x, local)
            self.assertTrue(((0 <= f) & (f <= 1)).all())
            self.assertEqual(f[0].sum(), 0.)
            self.assertEqual(f[1].sum(), 25. if local else 1.)
        for pred in forecasts(x, x, lambda z: z, shift, True).values():
            torch.testing.assert_close(pred, x)

    def test_baseline_and_batch_independence(self):
        rng = torch.Generator().manual_seed(123)
        x = torch.randn(4, 1, 24, 24, generator=rng) * .1
        y = x.clone()
        y[0, :, 10:13, 10:13] += 1
        encode = Smooth(.15).encode
        preds = forecasts(x, y, encode, shift, True)
        z = encode(y)
        orig = predict(shift, encode(x), z)["local"]
        mask = contrast(x, y)
        self.assertEqual(mask.tolist(), [True, False, False, False])
        torch.testing.assert_close(preds["full"], torch.where(mask[:, None, None, None], orig, z))
        torch.testing.assert_close(preds["half"], (preds["full"] + z) / 2)
        for k, single in forecasts(x[:1], y[:1], encode, shift, True).items():
            torch.testing.assert_close(single, preds[k][:1])

    def test_known_clean_translation(self):
        x = torch.zeros(4, 1, 24, 24)
        x[:, :, 10:13, 10:13] = 1
        i = torch.arange(4)
        y = shift(x)[i, i]
        preds = forecasts(x, y, lambda z: z, shift, True)
        for k in ("full", "signal", "mask"):
            torch.testing.assert_close(preds[k], shift(y)[i, i])

    def test_speed_bank_and_simulator(self):
        from scenes import scenes
        from speed import bank

        rng = torch.Generator().manual_seed(7)
        groups = [torch.rand(8, 8, 8, generator=rng) for _ in range(2)]
        for step in (1, 2, 3):
            x, y, _, _, action, _, target = scenes(groups, 450, 0., .6, 16, step=step)
            shifts = bank(y - x)
            torch.testing.assert_close(shifts[:, 8:], shift(y - x))
            pred = y + shifts[torch.arange(16), 4 * (step - 1) + action]
            torch.testing.assert_close(pred, target)
        with self.assertRaises(ValueError):
            scenes(groups, 450, 0., .6, 16, step=4)
