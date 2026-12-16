import unittest

import torch

from continual import probe, stream, weights


class ContinualTests(unittest.TestCase):
    def test_unseen_target_cannot_change_own_forecast(self):
        x = torch.ones(3, 5, 1)
        y = torch.zeros(3, 5)
        y[-1] = 2.
        loss, state = stream(x, y, warmup=2)
        torch.testing.assert_close(loss, torch.tensor([4., 4.]))
        self.assertGreater(weights(state).item(), 0.)

    def test_merge_and_probe(self):
        g = torch.Generator().manual_seed(7)
        x = torch.randn(12, 8, 10, generator=g)
        y = torch.randn(12, 8, generator=g)
        _, first = stream(x[:6], y[:6], 2)
        _, second = stream(x[6:], y[6:], 2)
        _, total = stream(x, y, 2)
        torch.testing.assert_close(first+second, total)
        saved = total.clone()
        probe((x, y, None), total)
        torch.testing.assert_close(saved, total)
        self.assertEqual(total.numel()*total.element_size(), 880)

    def test_static_and_learning(self):
        x = torch.ones(30, 2, 1)
        y = torch.ones(30, 2)
        losses, _ = stream(x, y, 0)
        self.assertLess(losses[0], losses[1])
        losses, state = stream(x*0, y*0, 0)
        self.assertFalse(weights(state).any())
        self.assertFalse(losses.any())

    def test_selection_is_causal_and_uses_no_targets(self):
        from recall_video import select
        x = torch.eye(2).unsqueeze(1).repeat(4, 1, 1)
        grams = torch.diag_embed(torch.eye(2)).double()
        slots = select(x, grams)
        self.assertEqual(slots[0], 0)
        changed = x.clone()
        changed[3:] = changed[3:].flip(2)*10
        torch.testing.assert_close(slots[:3], select(changed, grams)[:3])
        self.assertEqual(select(changed[:1], grams.flip(0))[0], 1)

    def test_no_context_label_in_recall(self):
        from recall_video import compare
        x = torch.randn(10, 4, 2)
        y = torch.randn(10, 4)
        _, a = stream(x, y, 0)
        _, b = stream(x, -y, 0)
        batch = x, y, 1.
        self.assertEqual(compare(batch, [a, b], 0)["mse"]["recall"],
                         compare(batch, [a, b], 1)["mse"]["recall"])

    def test_six_distinct_contexts(self):
        from recall_video import select
        grams = torch.diag_embed(torch.eye(6)).double()
        for i in range(6):
            x = torch.eye(6)[i].reshape(1, 1, 6).repeat(4, 1, 1)
            self.assertEqual(select(x, grams).tolist(), [i]*4)
