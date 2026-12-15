import unittest

import torch

from language import Features, TRAIN, TEST, controls, phrases, routing, state_scores, trial
from motion import credit, world


class LanguageTests(unittest.TestCase):
    def test_splits(self):
        train, test = [set(sum(phrases(t), [])) for t in (TRAIN, TEST)]
        self.assertEqual((len(train), len(test)), (48, 48))
        self.assertFalse(train & test)
        self.assertEqual(set(" ".join(train).split()), set(" ".join(test).split()))
        for seed in range(60, 65):
            _, seen, unseen, held = world(seed)
            self.assertFalse(held[seen[:, [0, 2]]].any())
            self.assertTrue(held[unseen[:, [0, 2]]].all())

    def test_word_order_and_window(self):
        data = controls(60)
        bag, pair, window = Features(1), Features(2), Features(2, 3)
        torch.testing.assert_close(bag(data["novel"]), bag(data["swapped"]))
        self.assertFalse(torch.equal(pair(data["novel"]), pair(data["swapped"])))
        self.assertEqual(pair.vocab, window.vocab)
        token = pair.vocab.index(("choisis", "droite"))
        self.assertEqual(window(data["gap2"])[0, 0, token], 1)
        self.assertEqual(window(data["gap3"])[0, 0, token], 0)
        self.assertEqual(pair(data["gap2"])[0, 0, token], 0)

    def test_absence(self):
        features = Features(2)
        x = features(controls(60)["absent"])
        torch.testing.assert_close(routing(x, torch.randn(len(features.vocab), 4)),
                                   torch.full((4, 4), 0.25))

    def test_factored_score(self):
        z = torch.eye(4)
        rows = torch.tensor([(p, a, (p+a) % 4) for a in range(4) for p in range(4)])
        forecasts = z[(torch.arange(4)[:, None] + torch.arange(4)) % 4]
        scores = state_scores(rows, z, forecasts)
        p, a, q = rows.T
        direct = credit(forecasts[p, a], z, q)
        self.assertEqual(direct, scores.diag().mean().item())
        torch.testing.assert_close(scores, torch.eye(4))

    def test_smoke(self):
        r = trial(60, 2, 2)
        self.assertEqual(r["window"]["parameters"], r["bigrams"]["parameters"])
        self.assertEqual(r["words"]["absent"]["direction"], 0.25)
