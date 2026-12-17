import unittest
import torch

from repair_rhythm import repair, repair_features, TEST
from rhythm_hits import features
from rhythm_stress import sample, TRAIN


class RepairRhythmTest(unittest.TestCase):
    def test_intervals(self):
        self.assertEqual(repair([10,40,70,100,115,130]), (30,130,0.,'extra'))
        self.assertEqual(repair([10,40,70,100,160]), (30,160,0.,'drop'))
        self.assertIsNone(repair([10,40,70,100,145]))
        self.assertIsNone(repair([10,40,70]))

    def test_causal_prefix(self):
        rms, _, _ = sample(80, 'combined')
        n = 20
        altered = rms.clone()
        altered[(20+n-1)*5-3:] = .9
        a = repair_features(rms,n,features(rms,n))
        b = repair_features(altered,n,features(altered,n))
        self.assertEqual(a.shape,(n,14))
        self.assertTrue(torch.equal(a,b))
        self.assertEqual(tuple(TEST),tuple(range(80,100)))
        self.assertFalse(set(TEST)&set(TRAIN))
