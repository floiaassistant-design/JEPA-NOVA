import unittest

import torch

from video_memory import breaks, histories


class MemoryTests(unittest.TestCase):
    def test_strict_delay(self):
        stats = torch.arange(30, dtype=torch.float64).reshape(6, 5)
        cuts = torch.zeros(6, dtype=torch.bool)
        h = histories(stats, cuts)
        torch.testing.assert_close(h["full"], h["reset"])
        torch.testing.assert_close(h["full"][4], stats[:4].sum(0))
        stats[4:] = 1e4
        for key, values in histories(stats, cuts).items():
            torch.testing.assert_close(values[:5], h[key][:5])

    def test_forget_mixed_pairs(self):
        frames = torch.zeros(8, 1, 4, 4)
        frames[3:] = 1
        flags = breaks(frames[:-2], frames[1:-1])
        self.assertEqual(flags.tolist(), [False, False, True, False, False, False])
        h = histories(torch.ones(6, 5), flags)
        torch.testing.assert_close(h["reset"][:, 0], torch.tensor([0., 1., 0., 0., 1., 2.]))

    def test_half_life(self):
        stats = torch.zeros(10, 5, dtype=torch.float64)
        stats[0] = 1.
        h = histories(stats, torch.zeros(10, dtype=torch.bool))
        self.assertAlmostEqual(h["recent"][9, 0].item(), .5)

    def test_pause_keeps_history_skip_excludes_two_samples(self):
        cuts = torch.tensor([False, False, True, False, False])
        h = histories(torch.ones(5, 5), cuts, controls=True)
        torch.testing.assert_close(h["pause"][:, 0], torch.tensor([0., 1., 0., 3., 4.]))
        torch.testing.assert_close(h["skip"][:, 0], torch.tensor([0., 1., 0., 1., 2.]))
