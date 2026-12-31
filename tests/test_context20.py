import unittest

import numpy as np

from nova_context20 import Verifier, contrast, ranking, summarize
from nova_exit20 import Crossing
from nova_confirm20 import displacement, index, trigger
from nova_audit20 import audit


class ContextTest(unittest.TestCase):
    def test_signed_contrast_near_corner(self):
        frame = np.full((120,120,3), 128, np.uint8)
        frame[12:36,12:36] = (28,128,228)
        np.testing.assert_array_equal(contrast(frame, (24,24)), [-100,0,100])
        with self.assertRaises(ValueError):
            contrast(frame[:48,:48], (24,24))

    def test_flat_anchor_does_not_assert_absence(self):
        frame = np.zeros((144,144,3), np.uint8)
        model = Verifier(frame, (72,72))
        self.assertTrue(model.fragile)
        self.assertEqual(model.step(frame)[3]['three'], 'unsure')

    def test_equal_coverage_stable(self):
        rows = [(0,2,2,True)] + [(0,1,1,False)]*3
        self.assertEqual(ranking(rows), dict(total=4, kept=3, A=1, D=0, max=0))

    def test_transition_excluded(self):
        rows = {t: ((24,24),0,0,dict(test='unsure' if t==1 else 'absent'))
                for t in (1,2,3)}
        self.assertEqual(summarize(rows,1,3,{1:(24,24)})['test'],
                         dict(visible_unsure=1, missing_absent=1, delay=0))

    def test_outward_and_reversal(self):
        path = [(x,100) for x in (80,70,60,50,40)]
        self.assertIsNone(trigger(0,path[:-1]))
        self.assertEqual(trigger(0,path), (4,(40,100),0,8))
        model = Crossing()
        flags = [model.step(t,p) for t,p in enumerate(path+[(60,100)]*4)]
        self.assertFalse(flags[7]['latch'])
        self.assertTrue(flags[8]['latch'])
        self.assertFalse(flags[8]['cancel'])
        self.assertFalse(flags[8]['edge'])

    def test_parallel_motion(self):
        self.assertIsNone(trigger(0, [(30,y) for y in range(90,160,8)]))

    def test_outward_block_and_ties(self):
        frame = np.zeros((120,120,3), np.uint8)
        self.assertEqual(displacement(frame,frame,(32,60),0), 0)
        frame[48:72,20:44] = 255
        after = np.roll(frame,-8,axis=1)
        self.assertEqual(displacement(frame,after,(32,60),0), 8)
        self.assertEqual(displacement(frame,after,(32,60),1), -8)

    def test_counterfactual_indices(self):
        self.assertEqual(index(12,10,5,'stop'), 10)
        self.assertEqual(index(12,10,5,'reverse'), 8)
        self.assertEqual(index(20,10,5,'reverse'), 5)
        self.assertEqual(index(9,10,5,'reverse'), 9)

    def test_early_alarm_not_hidden(self):
        result = audit(dict(moves=[8,8],trigger=44,due=49),38,60,True)
        self.assertEqual(result['transition_alerts'],11)
        self.assertEqual(result['offset'],-11)
        self.assertEqual(result['late_stop_alerts'],9)
