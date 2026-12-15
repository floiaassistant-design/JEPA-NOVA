import unittest
from collections import Counter

import torch

from uncertainty import (design, geometry, marker_groups, posterior, successors,
                         trial, votes, world)


class UncertaintyTests(unittest.TestCase):
    def test_reserved_scenes_and_words(self):
        for seed in range(190, 195):
            _, train, test, held = world(seed)
            q, v, p, a, target = design(seed, train)
            self.assertEqual(len(q), 6144)
            self.assertFalse((v == q[:, None]).any())
            self.assertFalse((a == target[:, None]).any())
            self.assertFalse(held[p].any())
            self.assertFalse(held[successors(train, len(held))[p, a]].any())
            self.assertTrue(held[test[:, [0, 2]]].all())
            self.assertEqual(target.bincount().tolist(), [1536] * 4)

    def test_geometric_directions(self):
        pairs, train, test, _ = world(190)
        p, a, q = torch.cat((train, test)).T
        torch.testing.assert_close(votes(geometry(pairs), pairs, p, q), a)

    def test_missing_word_and_conflict(self):
        query = torch.tensor([3])
        v = torch.tensor([[0, 1, 2, 0]])
        a = torch.tensor([[1, 2, 3, 0]])
        for n in range(5):
            probs = posterior(query, v[:, :n], a[:, :n])[0]
            self.assertAlmostEqual(probs.sum().item(), 1)
            if n == 0:
                self.assertEqual(probs.max().item(), 0.25)
            if n == 3:
                self.assertGreater(probs[0].item(), 0.9)
            if n == 4:
                self.assertEqual(probs[0].item(), probs[1].item())
                self.assertLess(probs.max().item(), 0.5)

    def test_marker_balance(self):
        groups = marker_groups()
        for a, b, m in zip(groups["hidden"], groups["marked"], groups["mixed"]):
            self.assertEqual(Counter(a) + Counter(b), Counter(m * 2))

    def test_smoke(self):
        r = trial(190, 2, 2, 1)
        self.assertEqual(r["geometry"]["3"]["direction"], 1.)
        self.assertEqual(r["geometry"]["silent"]["direction"], 0.)
        self.assertEqual(r["geometry"]["conflict"]["direction"], 0.5)

    def test_selective_verification(self):
        from uncertainty import verify
        query = torch.tensor([3])
        verbs = torch.tensor([[0, 1, 2]])
        observations = verbs[:, None].repeat(1, 3, 1)
        result = verify(query, verbs, query, observations)
        self.assertEqual(result["adaptive"]["requests"], 6)
        self.assertEqual(result["adaptive"]["direction"], 1.)
        observations[0, 0, 0] = 3
        result = verify(query, verbs, query, observations)
        self.assertEqual(result["adaptive"]["requests"], 7)
        self.assertEqual(result["adaptive"]["direction"], 1.)
        self.assertEqual(result["single"]["confident_error"], 1.)
        observations[:, :, 0] = 3
        result = verify(query, verbs, query, observations)
        self.assertEqual(result["adaptive"]["confident_error"], 1.)

    def test_missing_vote_is_neutral(self):
        query = torch.tensor([1])
        words = torch.tensor([[0, 2]])
        actions = torch.tensor([[3, -1]])
        torch.testing.assert_close(posterior(query, words, actions),
                                   posterior(query, words[:, :1], actions[:, :1]))
