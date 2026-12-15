import unittest

import torch

from horizon import FourSteps, advance, successors, trial
from motion import MatrixModel, world


class HorizonTests(unittest.TestCase):
    def test_training_closure(self):
        for seed in range(40, 45):
            pairs, train, test, held = world(seed)
            table = successors(train, len(pairs))
            self.assertTrue((table[held] == -1).all())
            self.assertFalse(held[table[~held]].any())
            self.assertTrue(held[successors(test, len(pairs))[held]].all())
            with self.assertRaises(ValueError):
                successors(train[1:], len(pairs))

    def test_latent_step(self):
        model = MatrixModel(True)
        x = torch.eye(64)[:4]
        pred, z = model(x, torch.eye(4))
        torch.testing.assert_close(pred, advance(z, model.pairs(model.weights), torch.arange(4)))

    def test_stopped_target_and_rollout_gradient(self):
        pairs, train, _, _ = world(40)
        loss = FourSteps(True, 40)
        loss.prepare(train, len(pairs))
        model = MatrixModel(True)
        pred = torch.randn(8, 16, requires_grad=True)
        _, a, q = train[:8].T
        loss(model, torch.randn(len(pairs), 64), pred, a, q).backward()
        self.assertIsNone(model.encoder[0].weight.grad)
        self.assertGreater(pred.grad.norm().item(), 0)
        self.assertGreater(model.weights.grad.norm().item(), 0)

    def test_reproducibility(self):
        for mode in ("mixed", "straight", "single", "return"):
            a, b = [trial(mode, 40, 2) for _ in range(2)]
            for key in ("accuracy", "step_4", "AAAB", "ABAB"):
                self.assertEqual(a[key], b[key])
                self.assertTrue(0 <= a[key] <= 1)

    def test_return_penalty(self):
        from horizon import RoundTrip
        model = MatrixModel(True)
        penalty = RoundTrip()
        penalty.prepare(None, 0)
        with torch.no_grad():
            model.weights.copy_(torch.eye(16).expand(2, -1, -1))
        self.assertEqual(penalty.combine(0, model, None, None, None, None).item(), 0)
        with torch.no_grad():
            model.weights.mul_(2)
        self.assertEqual(penalty.combine(0, model, None, None, None, None).item(), 9)
