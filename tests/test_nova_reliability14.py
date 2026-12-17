import unittest
import torch
from nova_reliability14 import ARMS, SEEDS, scene, scores, measure


class ReliabilityTest(unittest.TestCase):
    def test_permutation_and_target_isolation(self):
        x, k, y = scene(42, 64, 'standard')
        w = torch.tensor([1.2, -.1])
        before = {a: scores(x, k, a, w) for a in ARMS}
        y.zero_()
        perm = [2, 0, 1]
        for a in ARMS:
            torch.testing.assert_close(before[a], scores(x[:, perm], k[:, perm], a, w))

    def test_anti_reliable_source(self):
        x = torch.tensor([[1., 1., -1.]])
        k = torch.tensor([[0, 0, 12]])
        self.assertGreater(scores(x, k, 'majority').item(), 0)
        self.assertLess(scores(x, k, 'fixed').item(), 0)
        self.assertEqual(measure(torch.tensor([0.]), torch.tensor([1.]), 1.)['risk'], None)

    def test_splits(self):
        self.assertEqual(len({s+d for s in SEEDS for d in (0, 100, 200, 300, 400)}), 25)
