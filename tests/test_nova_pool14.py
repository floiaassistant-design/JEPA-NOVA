import unittest
import torch
from nova_lag14 import REGIMES, scene
from nova_pool14 import ARMS, SEEDS, Predictor, features, signed_max


class InvariantPoolTest(unittest.TestCase):
    def test_permutation_and_ties(self):
        c = torch.tensor([[.9, -.9, .2, -.1, .0], [.2, -.7, .1, .6, .3]])
        v = torch.cat((torch.randn(2, 8), c), 1)
        perm = torch.tensor([4, 1, 3, 0, 2])
        w = torch.cat((v[:, :8], c[:, perm]), 1)
        torch.testing.assert_close(signed_max(c), torch.tensor([[0.], [-.7]]))
        for arm in ("max", "shared"):
            net = Predictor(arm)
            torch.testing.assert_close(net(v), net(w), atol=1e-6, rtol=1e-5)

    def test_targets_and_splits(self):
        p, future, dest, turn = scene(42, 64, .35)
        before = {arm: features(p, arm) for arm in ARMS}
        future.zero_()
        dest.zero_()
        turn.zero_()
        for arm in ARMS:
            torch.testing.assert_close(before[arm], features(p, arm))
        offsets = [0] + [v[0] for v in REGIMES.values()]
        self.assertEqual(len({s+d for s in SEEDS for d in offsets}), 25)

    def test_parameter_budget(self):
        sizes = {a: sum(p.numel() for p in Predictor(a).parameters()) for a in ARMS}
        self.assertEqual(sizes["shared"], sizes["max"]+1)
        self.assertLess(sizes["shared"], sizes["indexed"])
