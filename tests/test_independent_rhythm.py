import unittest
import torch

from independent_rhythm import sample, prepare, TRAIN, VALID, TEST
from rank_alerts import transform


class IndependentRhythmTest(unittest.TestCase):
    def test_partitions_and_paired_targets(self):
        self.assertEqual(len(set(TRAIN+VALID+TEST)),len(TRAIN+VALID+TEST))
        for seed in range(100,103):
            a=sample(seed,'clean')
            b=sample(seed,'combined')
            self.assertTrue(torch.equal(a[1],b[1]))
            self.assertEqual(a[2:],b[2:])
            self.assertFalse(torch.equal(a[0],b[0]))
            self.assertEqual(len(a[2]),24)
            self.assertEqual(len(a[4]),5)
            self.assertEqual(len(a[5]),5)
            self.assertTrue(a[3])

    def test_features_and_causal_rank(self):
        (x,y),hits,quiet=prepare(100,'combined')
        self.assertEqual(x['adaptive'].shape,(len(y),14))
        self.assertEqual(x['rhythm'].shape,(len(y),14))
        scores=[float(i%7) for i in range(100)]
        self.assertEqual(transform(scores,'rank')[:40],transform(scores[:40],'rank'))
