import unittest

from timing_fusion import delayed,timing,FLOOR,TRAIN,VALID,TEST
from synthetic_motion_fusion import VALID as B_VALID,TEST as B_TEST


class TimingFusionTest(unittest.TestCase):
    def test_delay_and_causality(self):
        scores=[1.,2.,3.,4.]
        self.assertEqual(delayed(scores,0),scores)
        self.assertEqual(delayed(scores,1),[FLOOR,1.,2.,3.])
        self.assertEqual(delayed(scores,2),[FLOOR,FLOOR,1.,2.])
        for lag in (0,1,2):
            self.assertEqual(delayed(scores,lag)[:2],delayed(scores[:2],lag))
        self.assertFalse(set(VALID+TEST)&set(TRAIN+B_VALID+B_TEST))
        self.assertFalse(set(VALID)&set(TEST))

    def test_early_unmatched(self):
        self.assertEqual(timing([1.]+[0.]*9,[2300000],.5),1)
        self.assertEqual(timing([1.]+[0.]*9,[2100000],.5),0)
        self.assertEqual(timing([1.]+[0.]*9,[2400000],.5),0)
        self.assertEqual(timing([1.]+[0.]*9,[],.5),0)
