import unittest

import torch

from reliability import allocate, calibrate, detect_swap, trial, world
from sources import DICTS, evidence, normalize
from uncertainty import posterior


class ReliabilityTests(unittest.TestCase):
    def test_partition(self):
        for seed in (*range(220, 225), *range(230, 235)):
            _, train, test, held = world(seed)
            self.assertFalse(held[train[:, [0, 2]]].any())
            self.assertTrue(held[test[:, [0, 2]]].all())

    def test_fixed_budget(self):
        context = torch.tensor([0] * 6 + [1] * 2)
        ab = torch.zeros(8, 2, dtype=torch.long)
        rates = torch.tensor([[.9, .8, .7], [.5, .4, .3], [.6, .6, .9], [.5, .4, .8]])
        _, choice, masks = allocate(context, ab, rates, 42)
        self.assertTrue(all(int(m.sum()) == 2 for m in masks.values()))
        torch.testing.assert_close(masks["estimated"], context.bool())
        self.assertEqual(choice.tolist(), [0] * 6 + [2] * 2)

    def test_calibration_and_swap(self):
        ctx = torch.tensor([0, 0, 1, 1])
        ab = torch.tensor([[0, 1], [1, 0], [1, 1], [0, 0]])
        answers = torch.cat((ab, ab[:, :1]), dim=1)
        rates, counts = calibrate(ctx, answers, torch.zeros(4, dtype=torch.long))
        self.assertEqual(counts.tolist(), [0, 2, 2, 0])
        self.assertTrue(torch.isfinite(rates).all())
        self.assertEqual(detect_swap(ctx, ab, counts), 0)
        self.assertEqual(detect_swap(ctx ^ 1, ab, counts), 1)

    def test_noise_likelihood(self):
        query = torch.tensor([1])
        v = torch.tensor([[0, 2, 3]])
        torch.testing.assert_close(normalize(evidence(DICTS, v, v, query, odds=12.)),
                                   posterior(query, v, v, odds=12.))

    def test_smoke(self):
        r = trial(220, steps=2, repeats=4, verb_repeats=1)
        self.assertEqual(r["stable"]["estimated"]["checks"], 96)
        self.assertEqual(r["synonyms"]["episodes"], 576)
