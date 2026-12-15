import unittest

import torch

from positions import FactorEncoder, VARIANTS, partition, render, trial


class PositionTests(unittest.TestCase):
    def test_reserved_rectangle(self):
        for seed in range(20, 25):
            train, test, held = partition(seed)
            self.assertEqual(held.sum().item(), 8)
            self.assertFalse(held[train[:, [0, 2]]].any())
            self.assertEqual(len(train), 212)
            p, a, q = test.T
            self.assertTrue((held[p] | held[q]).all())
            self.assertEqual((~held[p]).sum().item(), 12)
            self.assertEqual((~held[q]).sum().item(), 12)
            self.assertEqual((held[p] & held[q]).sum().item(), 20)
            self.assertEqual(len(set(map(tuple, torch.cat((train, test)).tolist()))), 256)

    def test_wrap_cross(self):
        image = render(torch.tensor([0]), 0.8, True)[0]
        self.assertEqual(image.nonzero().flatten().tolist(), [0, 1, 7, 8, 56])
        self.assertEqual(image.argmax().item(), 0)
        self.assertAlmostEqual(image.sum().item(), 1.6, places=5)

    def test_additive_structure(self):
        z = FactorEncoder()(torch.eye(64))
        torch.testing.assert_close(z[0] + z[9], z[1] + z[8])

    def test_all_predictors(self):
        for name in VARIANTS:
            result = trial(name, 20, steps=2)
            for key in ("point", "cross"):
                self.assertTrue(0 <= result[key] <= 1)

    def test_pair_collisions(self):
        from pairs import audit, signature
        self.assertEqual(signature((0, 9), False), signature((1, 8), False))
        self.assertNotEqual(signature((0, 9), True), signature((1, 8), True))
        self.assertEqual(audit(False)["signatures"], 1232)
        self.assertEqual(audit(True)["signatures"], 2016)
