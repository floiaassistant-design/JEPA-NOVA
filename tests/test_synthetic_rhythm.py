import unittest
import torch

from synthetic_rhythm import sample


class SyntheticRhythmTest(unittest.TestCase):
    def test_paired_gap_multiset_and_duration(self):
        for seed in range(5):
            regular, a = sample(seed, False)
            shuffled, b = sample(seed, True)
            self.assertEqual(sorted(a), sorted(b))
            self.assertEqual(len(regular[1]), len(shuffled[1]))
            self.assertNotEqual(a, b)
            self.assertTrue(torch.equal(regular[1], sample(seed, False)[0][1]))
