import unittest

import torch

from identity_crossing import scenes, score


class CrossingTests(unittest.TestCase):
    def test_hidden_crossing(self):
        r = scenes(128, 23, True)
        x = r["clean"]
        center = 2*x[:, :, 1]-x[:, :, 0]
        torch.testing.assert_close(center[:, 0], center[:, 1])
        torch.testing.assert_close(3*x[:, :, 1]-2*x[:, :, 0], x[:, :, 2])
        self.assertEqual(r["history"].shape, (128, 2, 2, 2))
        self.assertEqual(set(r["label"].tolist()), {0, 1})

    def test_candidate_exchange(self):
        r = scenes(128, 32, True)
        pred = r["history"][:, :, -1]
        a = score(pred, r)
        b = score(pred, dict(r, candidates=r["candidates"].flip(1), label=1-r["label"]))
        self.assertEqual(a["accuracy"], b["accuracy"])
        self.assertEqual(a["both"], b["both"])
        self.assertAlmostEqual(a["ambiguous"]["brier"], b["ambiguous"]["brier"], places=6)

    def test_opposite_labels(self):
        r = scenes(64, 11, True)
        a = score(r["future"], r)
        self.assertEqual(a["both"], 1.)
        self.assertEqual(a["ambiguous"]["accuracy"], .5)
        self.assertGreaterEqual(a["ambiguous"]["brier"], .25)
