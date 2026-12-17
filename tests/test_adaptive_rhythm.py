import unittest
import torch

from adaptive_rhythm import adaptive_features, TEST
from robust_rhythm import TEST as V_TEST
from rhythm_stress import TRAIN, TEST as U_TEST, sample
from rhythm_hits import features


class AdaptiveRhythmTest(unittest.TestCase):
    def test_causal_prefix(self):
        rms, _, _ = sample(60, 'combined')
        n = 20
        end = (20+n-1)*5-3
        altered = rms.clone()
        altered[end:] = .9
        a = adaptive_features(rms,n,features(rms,n))
        b = adaptive_features(altered,n,features(altered,n))
        self.assertEqual(a.shape,(n,14))
        self.assertTrue(torch.equal(a,b))

    def test_short_history_and_seeds(self):
        rms = torch.full((200,), .001)
        base = features(rms, 10)
        self.assertTrue(torch.equal(adaptive_features(rms,10,base),base['rhythm']))
        self.assertFalse(set(TEST) & (set(TRAIN)|set(U_TEST)|set(V_TEST)))
