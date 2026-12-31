import unittest

import numpy as np

from nova_border20 import Border, alarms, strip
from nova_entry20 import events
from nova_motion20 import coordinate, costs
from nova_return20 import inward, match, patch, replay, visibility


class BorderTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((360,640,3), np.uint8)
        self.rgb[120:168,40:88] = [220,100,60]

    def test_strip_clipped_and_oriented(self):
        for side in range(4):
            expected = (48,16) if side < 2 else (16,48)
            self.assertEqual(strip(self.rgb,side,(0,0)).shape[:2],expected)
        self.rgb[0,639] = 255
        self.assertEqual(strip(self.rgb,1,(639,0)).max(),255)

    def test_joint_requires_same_pixels(self):
        rgb = self.rgb.copy()
        rgb[96:144,:16] = [220,100,60]
        border = Border(rgb,(64,144),0,(24,144))
        current = rgb.copy()
        current[144:192,:16] = 255
        self.assertEqual(border.support(current),[.5,.5,0.])

    def test_contaminated_fallback(self):
        rgb = np.full_like(self.rgb,100)
        border = Border(rgb,(28,144),0,(24,144))
        self.assertEqual(border.support(rgb),[0.,1.,1.])
        self.assertEqual(alarms(False,[0.,0.,0.]),[0,0,0,0])
        self.assertEqual(alarms(True,[.1,.09,1.]),[1,0,1,0])

    def test_match_all_orientations(self):
        for side in range(4):
            center = coordinate((64,144),side)
            rgb = np.zeros_like(self.rgb)
            x,y = center
            rgb[y-24:y+24,x-24:x+24] = 255
            self.assertEqual(match(rgb,patch(rgb,center,24,4),side,144),(64,144))

    def test_motion_needs_consecutive_observations(self):
        self.assertFalse(inward((24,120),(32,161)))
        self.assertTrue(inward((24,120),(32,160)))
        self.assertIsNone(events({1:(24,100),2:None,3:(40,100)})['inward'])

    def test_causal_prefix_and_latch(self):
        trace = {0:(0.,(24,120)),1:(0.,(36,120)),2:(0.,(48,120)),3:(0.,None)}
        rows = replay(range(4),0,1,trace)
        self.assertEqual(rows[:,2].tolist(),[0,1,0,0])
        np.testing.assert_array_equal(rows[:2],replay(range(2),0,1,trace))
        self.assertEqual(replay(range(4),0,1,trace,{(1,2):False})[:,2].tolist(),[0,1,1,1])

    def test_stationary_and_translated_blocks(self):
        a,b = costs(self.rgb,self.rgb,(64,144),(76,144),0)
        self.assertEqual(a,0)
        self.assertGreater(b,a)
        moved = np.roll(self.rgb,12,axis=1)
        a,b = costs(self.rgb,moved,(64,144),(76,144),0)
        self.assertLess(b,a)

    def test_signed_roi_difference(self):
        dark = patch(self.rgb,(300,160),12)
        self.assertEqual(visibility(dark,dark+255),[1,0,0])
        self.assertEqual(visibility(dark,dark),[1,1,1])
