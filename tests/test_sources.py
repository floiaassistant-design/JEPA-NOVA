import unittest
from itertools import product

import torch

from sources import ALIASES, DICTS, consult, evidence, normalize, trial, verify
from uncertainty import posterior


class SourceTests(unittest.TestCase):
    def test_dictionary_families(self):
        self.assertEqual(len(ALIASES.unique(dim=0)), 144)
        self.assertTrue(all(len(set(row)) == 3 for row in ALIASES.tolist()))
        query = torch.arange(4)
        verbs = (query[:, None] + torch.arange(1, 4)) % 4
        torch.testing.assert_close(normalize(evidence(DICTS, verbs, verbs, query)),
                                   posterior(query, verbs, verbs))

    def test_analytical_rates(self):
        # Five equiprobable outcomes per source, one substitution.
        proposals = torch.tensor([[int(a==0), int(a==0), int(b==0), int(c==0)]
                                  for a, b, c in product(range(5), repeat=3)])
        r = consult(proposals, torch.zeros(len(proposals), dtype=torch.long))
        self.assertAlmostEqual(r["repeat"]["errors"], 0.20)
        self.assertAlmostEqual(r["second"]["coverage"], 0.68)
        self.assertAlmostEqual(r["second"]["errors"], 0.04)
        self.assertAlmostEqual(r["third"]["errors"], 0.104)
        self.assertAlmostEqual(r["third"]["sources"], 2.32)

    def test_no_majority(self):
        r = consult(torch.tensor([[0, 0, 1, 2]]), torch.tensor([2]))
        self.assertIsNone(r["third"]["risk"])
        self.assertEqual(r["third"]["coverage"], 0)

    def test_verification_threshold(self):
        mass = torch.tensor([[99., 1., 1., 1.], [1., 1., 1., 1.]])
        result, ask = verify(mass, torch.tensor([1, 2]))
        self.assertEqual(ask.tolist(), [False, True])
        torch.testing.assert_close(result[0], normalize(mass)[0])
        self.assertEqual(result[1].argmax().item(), 2)

    def test_smoke(self):
        r = trial(210, 2, 1, 1)
        self.assertEqual(r["synonyms"]["episodes"], 576)
        self.assertEqual(r["bijective"]["episodes"], 96)
        self.assertTrue(0 <= r["synonyms"]["direct"]["direction"] <= 1)
