import unittest
import torch

from rhythm_hits import features
from rhythm_stress import sample, TRAIN, TEST


class RhythmStressTest(unittest.TestCase):
    def test_paired_targets_and_observation_counts(self):
        for seed in range(4):
            clean, y, n = sample(seed, 'clean')
            self.assertEqual(n, 33)
            for regime, expected in [('drop', 27), ('extra', 39), ('combined', 33)]:
                rms, target, count = sample(seed, regime)
                self.assertEqual(count, expected)
                self.assertTrue(torch.equal(y, target))
                self.assertFalse(torch.equal(clean, rms))
            self.assertTrue(torch.equal(clean, sample(seed, 'clean')[0]))
        self.assertFalse(set(TRAIN) & set(TEST))

    def test_features_use_only_causal_prefix(self):
        rms, y, _ = sample(20, 'combined')
        n = 20
        end = (20+n-1)*5-3
        modified = rms.clone()
        modified[end:] = 0.9
        a, b = features(rms, n), features(modified, n)
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]))
