import unittest
import torch

from robust_rhythm import estimate, robust_features, TEST
from rhythm_stress import sample, TRAIN, TEST as OLD_TEST
from rhythm_hits import features


class RobustRhythmTest(unittest.TestCase):
    def test_period_and_startup(self):
        self.assertIsNone(estimate([10, 40, 70]))
        self.assertEqual(estimate([10, 40, 70, 100]), (30, 100, 0.))

    def test_causal_prefix(self):
        rms, _, _ = sample(40, 'combined')
        n = 20
        end = (20+n-1)*5-3
        altered = rms.clone()
        altered[end:] = .9
        a = robust_features(rms, n, features(rms,n))
        b = robust_features(altered,n,features(altered,n))
        self.assertEqual(a.shape, (n,14))
        self.assertTrue(torch.equal(a,b))
        self.assertFalse(set(TEST) & (set(TRAIN)|set(OLD_TEST)))
