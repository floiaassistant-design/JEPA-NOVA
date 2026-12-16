import unittest

import torch

from compact_turn import ambiguity, compact, features, paired


class CompactTurnTests(unittest.TestCase):
    def test_feature_equivalence(self):
        x = torch.randn(4, 8, 2, 4)
        x[0, :, :, :2] = 0
        w = torch.arange(8).float()/8
        torch.testing.assert_close(compact(w)(x), features(x)@w)
        torch.testing.assert_close(compact(w)(x[..., [1, 0, 3, 2]]), compact(w)(x).flip(-1))

    def test_prefix_is_shared(self):
        a, b = paired(128, 83)
        self.assertTrue(torch.equal(a[:, :, :3], b[:, :, :3]))
        self.assertFalse(torch.equal(a[:, :, 3], b[:, :, 3]))
        a, b = paired(128, 83, straight=True)
        torch.testing.assert_close(a, b)

    def test_floor(self):
        z = torch.zeros(4, 2)
        models = dict.fromkeys(('six', 'turn', 'eight', 'mixed'), lambda x: z)
        result = ambiguity(z, z, z+1, z-1, models)
        self.assertAlmostEqual(result['floor'], 2**.5)
        self.assertEqual(result['floor'], result['mixed'])
