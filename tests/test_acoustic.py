import unittest

import torch

from acoustic import H, W, N, Predictor, grid, spectrum, tones, trial
from references import BLOCK, alerts


class AcousticTests(unittest.TestCase):
    def test_positions_and_walls(self):
        for seed in range(260, 265):
            train, held, targets = grid(seed)
            p, a = train.T
            self.assertEqual(len(held), 8)
            self.assertFalse(torch.isin(p, held).any())
            self.assertFalse(torch.isin(targets[p, a], held).any())
            self.assertEqual(targets[0].tolist(), [1, 0, W, 0])
            self.assertEqual(targets[-1].tolist(), [N-1, N-2, N-1, N-1-W])
            self.assertTrue(all(len(set(row)) == 4 for row in targets[held].tolist()))

    def test_paired_spectra(self):
        x = spectrum(tones(8, torch.Generator().manual_seed(7)))
        self.assertEqual(x.shape, (8, 2, 33))
        self.assertEqual(x.argmax(2).tolist(), [[4, 10]] * 8)
        torch.testing.assert_close(x.mean(1), x.flip(1).mean(1))

    def test_no_sign_leak(self):
        image = torch.eye(N)[:4]
        audio = spectrum(tones(4, torch.Generator().manual_seed(3)))
        a = torch.arange(4)
        for mode in ("ordered", "pooled", "centroid"):
            model = Predictor(mode == "centroid")
            pred, _ = model(image, a, audio, mode)
            other, _ = model(image, a ^ 1, audio, mode)
            torch.testing.assert_close(pred, other)

    def test_smoke(self):
        for mode in ("ordered", "pooled", "oracle", "centroid"):
            r = trial(260, mode, 2)
            self.assertTrue(0 <= r["accuracy"] <= 1)

    def test_reference_noise_and_copying(self):
        y = torch.zeros(BLOCK, dtype=torch.long)
        x = torch.ones(BLOCK, 3, dtype=torch.long)
        draws = torch.ones(3, 1, 24)
        self.assertTrue(alerts(x, y, draws, "exact", 24).item())
        draws[2] = 0
        self.assertFalse(alerts(x, y, draws, "dependent", 24).item())
        x[:24] = 0
        self.assertFalse(alerts(x, y, draws, "noisy", 24).item())
