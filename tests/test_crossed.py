import unittest

import torch

from crossed import (POSITIONS, TEST, UNSEEN, SharedReader, corpus, crossed_phrases,
                     language, dynamics)
from language import DIRECTIONS
from motion import train_model, world
from transfer import LocalReader


class CrossedTests(unittest.TestCase):
    def test_positions_and_split(self):
        seen = set(sum(corpus(), []))
        for cue in UNSEEN:
            width = len(cue.split()) + 3
            unique = set()
            for pos in POSITIONS:
                for target, group in zip(DIRECTIONS, crossed_phrases(TEST, cue, pos)):
                    for s in group:
                        self.assertNotIn(s, seen)
                        self.assertNotIn(s, unique)
                        unique.add(s)
                        w = s.split()
                        self.assertEqual(len(w), 2 * width + 1)
                        self.assertTrue(all(w.count(d) == 1 for d in DIRECTIONS))
                        for part in (w[:width], w[width+1:]):
                            take = part[0] in ("choisis", "prends")
                            before = pos[0 if take else 1] == "B"
                            self.assertEqual(part[1] == cue.split()[0], before)
                            if take:
                                self.assertEqual(part[-1 if before else 1], target)
            self.assertEqual(len(unique), 384)

    def test_shared_padding_and_reversal(self):
        groups = corpus()
        model = SharedReader(groups).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()),
                         sum(p.numel() for p in LocalReader(groups).parameters()))
        x = model.encode([["choisis droite", "prends haut et ignore gauche"]])
        torch.testing.assert_close(model(x), model(x.flip(-1)))
        torch.testing.assert_close(model(x)[0, 0], model(x[:, :1, :2])[0, 0])

    def test_independent_seeds(self):
        model, _, test, _, _ = train_model("diagonal", 100, 0, init_seed=140, split_seed=141)
        ref = train_model("diagonal", 140, 0)[0]
        torch.testing.assert_close(test, world(141)[2])
        for a, b in zip(model.parameters(), ref.parameters()):
            torch.testing.assert_close(a, b)

    def test_smoke(self):
        r = language(130, 2, 2)
        self.assertEqual(len(r["shared"]["7"]), 4)
        self.assertEqual(r["long"]["steps"], 4)
        self.assertEqual(dynamics(100, 140, 2)["distinct"], 2016)

    def test_compaction(self):
        from crossed import CompactReader
        x = torch.tensor([[0, 0, 2, 0, 3, 0, 0, -1]])
        reader = CompactReader(corpus(), 1)
        self.assertEqual(reader.compact(x).tolist(), [[0, 2, 0, 3, 0, -1, -1, -1]])
        reader.remove = True
        self.assertEqual(reader.compact(x).tolist(), [[2, 3, -1, -1, -1, -1, -1, -1]])

    def test_balanced_unknown_markers(self):
        from crossed import CompactReader
        reader = CompactReader(corpus(), 1)
        for pos in POSITIONS:
            groups = crossed_phrases(TEST, UNSEEN[-1], pos, extra=True)
            x = reader.compact(reader.encode(groups))
            self.assertTrue(((x == 0).sum(-1) == 4).all())
            for word in DIRECTIONS:
                mask = x[..., 1:] == reader.index[word]
                self.assertTrue((x[..., :-1][mask] == 0).all())
