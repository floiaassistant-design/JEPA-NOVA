import math
import unittest

import torch

from experiment import dataset, inputs, Model, regularizer, run, MOVES, SIDE


class ExperimentTests(unittest.TestCase):
    def test_split_and_dynamics(self):
        train, test = dataset(0)
        a = set(map(tuple, train.tolist()))
        b = set(map(tuple, test.tolist()))
        self.assertEqual(len(a), 192)
        self.assertEqual(len(b), 64)
        self.assertFalse(a & b)
        for p, action, q in a | b:
            dx, dy = MOVES[action]
            self.assertEqual(q, ((p // SIDE + dy) % SIDE) * SIDE + (p % SIDE + dx) % SIDE)

    def test_shapes(self):
        train, _ = dataset(0)
        x, a, _ = inputs(train)
        pred, z = Model()(x, a)
        self.assertEqual(tuple(pred.shape), (192, 16))
        self.assertEqual(pred.shape, z.shape)

    def test_collapse_penalty(self):
        self.assertGreater(regularizer(torch.zeros(64, 16)).item(), regularizer(torch.eye(16).repeat(4, 1)).item())

    def test_smoke(self):
        result = run(0, 3)
        self.assertTrue(math.isfinite(result["latent_mse"]))
        self.assertTrue(0 <= result["accuracy"] <= 1)

    def test_reproducibility(self):
        a, b = run(1, 4), run(1, 4)
        self.assertEqual(a["accuracy"], b["accuracy"])
        self.assertAlmostEqual(a["latent_mse"], b["latent_mse"], places=6)


if __name__ == "__main__":
    unittest.main()
