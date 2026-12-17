import unittest
import torch

from synthetic_motion_fusion import (render_motion,motion_features,prepare,
                                     TRAIN,VALID,TEST)
from robust_training import TRAIN as A_TRAIN, VALID as A_VALID, TEST as A_TEST
from independent_rhythm import sample


class SyntheticMotionFusionTest(unittest.TestCase):
    def test_partitions_and_shapes(self):
        self.assertEqual(len(set(TRAIN+VALID+TEST)),len(TRAIN+VALID+TEST))
        self.assertFalse(set(TRAIN+VALID+TEST)&set(A_TRAIN+A_VALID+A_TEST))
        (a,y),h,q=prepare(190,'clean')
        (b,z),hh,qq=prepare(190,'combined')
        self.assertTrue(torch.equal(y,z))
        self.assertEqual((h,q),(hh,qq))
        self.assertEqual(a['fusion'].shape,(len(y),17))
        self.assertEqual(a['motion'].shape,(len(y),3))
        self.assertFalse(torch.equal(a['motion'],b['motion']))

    def test_observation_prefix(self):
        rms,y,hits,_,_,_=sample(190,'clean')
        obs=render_motion(190,len(rms),hits,'clean')
        n=20
        end=(20+n-1)*5-3
        altered=obs.clone()
        altered[end:]=100
        self.assertTrue(torch.equal(motion_features(obs,n),
                                    motion_features(altered,n)))
        self.assertTrue(torch.equal(obs,render_motion(190,len(rms),hits,'clean')))
