import unittest

import torch

from motion import credit, summarize, trial, world


class MotionTests(unittest.TestCase):
    def test_no_shared_scenes_or_returns(self):
        for seed in range(30, 35):
            pairs, train, test, held = world(seed)
            self.assertEqual(len(pairs), 2016)
            self.assertEqual((len(train), len(test)), (6016, 2048))
            self.assertFalse(held[train[:, [0, 2]]].any())
            self.assertTrue(held[test[:, [0, 2]]].all())
            self.assertEqual(test[:, 1].bincount().tolist(), [512] * 4)
            for rows in (train, test):
                triples = set(map(tuple, rows.tolist()))
                self.assertEqual(len(triples), len(rows))
                self.assertTrue(all((q, a ^ 1, p) in triples for p, a, q in triples))

    def test_translation_at_boundary(self):
        pairs, train, test, _ = world(30)
        rows = torch.cat((train, test))
        src = (pairs == torch.tensor([7, 63])).all(1).nonzero().item()
        dst = rows[(rows[:, 0] == src) & (rows[:, 1] == 0), 2].item()
        self.assertEqual(pairs[dst].tolist(), [0, 56])

    def test_margins_and_ties(self):
        pairs = world(30)[0]
        for name, count in (("axes", 1232), ("duplicate", 1232), ("diagonal", 2016)):
            x = summarize(pairs, name, 30)
            self.assertEqual(len(torch.unique(x, dim=0)), count)
        gallery = torch.tensor([[0.], [0.], [1.]])
        self.assertAlmostEqual(credit(gallery, gallery, torch.tensor([0, 1, 0])), 1 / 3)

    def test_smoke(self):
        r = trial("diagonal", 30, steps=2)
        self.assertEqual(r["parameters"], 896)
        self.assertTrue(0 <= r["accuracy"] <= 1)
        for step in (2, 4, 8):
            self.assertTrue(0 <= r[f"step_{step}"] <= 1)

    def test_orbit_period(self):
        _, _, rows, _ = world(30)
        p, a, q = rows.T
        table = torch.full((2016, 4), -1)
        table[p, a] = q
        current = p
        for _ in range(8):
            current = table[current, a]
            self.assertTrue((current >= 0).all())
        torch.testing.assert_close(current, p)
