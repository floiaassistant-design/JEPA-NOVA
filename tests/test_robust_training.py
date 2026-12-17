import unittest
import torch

from robust_training import train_keys, prepare, TRAIN, VALID, TEST
from alarm_normalization import VALID as Z_VALID, TEST as Z_TEST


class RobustTrainingTest(unittest.TestCase):
    def test_partitions_and_matched_training(self):
        a,b=train_keys('clean_train'),train_keys('mixed_train')
        self.assertEqual([s for s,_ in a],[s for s,_ in b])
        self.assertEqual(len(a),20)
        self.assertEqual(sum(r=='combined' for _,r in b),10)
        self.assertEqual(len(set(TRAIN+VALID+TEST)),len(TRAIN+VALID+TEST))
        self.assertFalse(set(TRAIN+VALID+TEST)&set(Z_VALID+Z_TEST))

    def test_same_targets_and_feature_count(self):
        (x,y),hits,quiet=prepare(151,'clean')
        (z,t),h,q=prepare(151,'combined')
        self.assertTrue(torch.equal(y,t))
        self.assertEqual((hits,quiet),(h,q))
        self.assertEqual(x['rhythm'].shape,z['rhythm'].shape)
        self.assertEqual(x['rhythm'].shape[1],14)
        self.assertFalse(torch.equal(x['rhythm'],z['rhythm']))
