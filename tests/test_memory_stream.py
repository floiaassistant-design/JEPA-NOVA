import unittest

import torch

from memory_stream import Memory, replay


class StreamTests(unittest.TestCase):
    def test_capacity_and_recall(self):
        memory = Memory("dual")
        x = torch.eye(3)
        for _ in range(8):
            memory.step(x[:1], torch.ones(1), False, False)
        saved = memory.states[0].clone()
        _, slot = memory.step(x[1:2], torch.ones(1), False, False)
        self.assertEqual(slot, 1)
        torch.testing.assert_close(saved, memory.states[0])
        pred, slot = memory.step(x[:1], torch.zeros(1), False, False)
        self.assertEqual(slot, 0)
        self.assertGreater(pred.item(), .99)
        memory.step(x[2:], torch.ones(1), False, False)
        self.assertEqual(len(memory.states), 2)

    def test_delay_and_cuts(self):
        x = torch.ones(12, 4, 3)
        y = torch.ones(12, 4)
        cuts = torch.zeros(13, dtype=torch.bool)
        cuts[8] = True
        for mode in ("single", "dual", "decay", "reset"):
            losses, _ = replay(x, y, cuts, mode)
            changed = y.clone()
            changed[7:9] = 100
            other, _ = replay(x, changed, cuts, mode)
            torch.testing.assert_close(losses[9:], other[9:])
            self.assertEqual(losses[8].item(), 1.)
            self.assertEqual(losses[9].item() == 1., mode == "reset")
            earlier, _ = replay(x, y, torch.zeros_like(cuts), mode)
            torch.testing.assert_close(earlier[:8], losses[:8])

    def test_no_allocation_without_signal(self):
        m = Memory("dual")
        m.step(torch.zeros(5, 3), torch.ones(5), False, False)
        self.assertEqual(len(m.states), 0)

    def test_blending_uses_only_observed_errors(self):
        from memory_rates import combine
        fast = torch.ones(8, 2)
        slow = torch.zeros_like(fast)
        truth = slow.clone()
        cuts = torch.zeros(9, dtype=torch.bool)
        cuts[4] = True
        preds = combine(fast, slow, truth, cuts)
        self.assertEqual(preds["weighted"][:, 0].tolist(), [.5, 0., 0., 0., .5, .5, 0., 0.])
        truth[2:] = 1.
        for key, changed in combine(fast, slow, truth, cuts).items():
            torch.testing.assert_close(preds[key][:3], changed[:3])

    def test_individual_rates_match_controls(self):
        from memory_rates import rates
        x = torch.randn(16, 8, 3)
        y = torch.randn(16, 8)
        cuts = torch.zeros(17, dtype=torch.bool)
        cuts[7] = True
        scores, _ = rates(x, y, cuts)
        for key in ("reset", "decay"):
            torch.testing.assert_close(scores[key], replay(x, y, cuts, key)[0])
