import unittest

import torch

from acoustic import N, Predictor, grid
from distance import cases, compose
from listening import conditions, listen, read


class ListeningTests(unittest.TestCase):
    def test_budget_and_no_lookahead(self):
        raw = next(conditions(325, 128))[2]
        prefix = read(raw[..., :64])
        for policy in ("select", "random"):
            hz, idx = listen(raw, policy, 325)
            self.assertEqual(len(idx.unique()), 32)
            other = raw.clone()
            other[..., 64:] = torch.randn_like(other[..., 64:])
            _, changed = listen(other, policy, 325)
            torch.testing.assert_close(idx, changed)
            expected = prefix.clone()
            expected[idx] = read(raw[idx])
            torch.testing.assert_close(hz, expected)

    def test_swap_and_fixed_window(self):
        raw = next(conditions(327, 16))[2]
        for policy in (64, 80, 128, "select", "random"):
            hz, _ = listen(raw, policy, 327)
            reverse, _ = listen(raw.flip(1), policy, 327)
            torch.testing.assert_close(hz.flip(1), reverse)
            if isinstance(policy, int):
                torch.testing.assert_close(hz, read(raw[..., :policy]))

    def test_no_training_endpoint_or_blocked_second_step(self):
        for seed in range(330, 340):
            train, held, targets = grid(seed)
            p, a = cases(held, targets)
            first = targets[p, a]
            self.assertTrue((first != p).all())
            self.assertTrue((targets[first, a] != first).all())
            self.assertFalse(torch.isin(train[:, 0], p).any())
            self.assertFalse(torch.isin(targets[train[:, 0], train[:, 1]], p).any())

    def test_compose_uses_heard_distance(self):
        model = Predictor(True)
        gallery = model.encode(torch.eye(N))
        p = torch.tensor([20, 20, 20])
        axis = torch.zeros_like(p)
        first, latent, projected = compose(model, gallery, p, axis, torch.tensor([200, 299, 300]))
        torch.testing.assert_close(first[0], first[2])
        torch.testing.assert_close(first[:2], latent[:2])
        torch.testing.assert_close(first[:2], projected[:2])
        self.assertFalse(torch.allclose(first[2], latent[2]))
