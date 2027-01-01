import unittest
from unittest.mock import patch as replace

import numpy as np

from nova_live20 import LiveExit, ReturnSearch
from nova_natural20 import appearance, location
from nova_rank21 import best, comparison, covered
from nova_return20 import patch, match


class LiveTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((360,640,3), np.uint8)
        self.rgb[120:168,40:88] = [220,100,60]
        self.xy = (64,144)

    def test_require_consecutive_frames(self):
        model = LiveExit(1,self.rgb,self.xy)
        with self.assertRaises(ValueError):
            model.step(3,self.rgb)
        with self.assertRaises(ValueError):
            model.step(2,self.rgb[:200])
        flags,xy = model.step(2,self.rgb)
        self.assertFalse(any(flags.values()))
        self.assertIsNone(xy)

    def test_hit_requires_motion(self):
        s = ReturnSearch(self.rgb,self.xy,0,144)
        s.step(1,self.rgb)
        s.step(2,self.rgb)
        self.assertEqual(list(s.hits),['first'])
        s.step(3,np.roll(self.rgb,12,axis=1))
        self.assertEqual(s.hits['verified'],(3,(76,144)))
        s.step(4,np.roll(self.rgb,24,axis=1))
        self.assertEqual(s.hits['verified'],(3,(76,144)))

    def test_false_jump_is_rejected(self):
        s = ReturnSearch(self.rgb,self.xy,0,144)
        with replace('nova_live20.match',side_effect=[(64,144),(76,144)]):
            s.step(1,self.rgb)
            s.step(2,self.rgb)
        self.assertIn('inward',s.hits)
        self.assertNotIn('verified',s.hits)

    def test_gap_cancels_pair(self):
        s = ReturnSearch(self.rgb,self.xy,0,144)
        s.step(1,self.rgb)
        s.step(2,np.zeros_like(self.rgb))
        s.step(3,np.roll(self.rgb,12,axis=1))
        self.assertNotIn('inward',s.hits)

    def test_diagnostics_use_valid_centers(self):
        template = patch(self.rgb,(24,144),24,4)
        scores = appearance(template,self.rgb,[(21,144),(120,144)])
        self.assertEqual(scores['rgb'][0],0.)
        self.assertGreater(scores['rgb'][1],0.)
        self.assertIsNone(location((24,144),151))

    def test_rank_agrees_with_legacy_grid(self):
        template = patch(self.rgb,self.xy,24,4)
        for t in (144,145):
            data = best(self.rgb,template,t)
            self.assertEqual(data['xy'],match(self.rgb,template,0,t))
            self.assertEqual(data['count'],675)
        self.assertEqual(best(self.rgb,template)['count'],2133)

    def test_coverage_includes_boundary(self):
        self.assertTrue(covered((12,24),[24,336]))
        self.assertFalse(covered((11,24),[24,336]))
        self.assertFalse(covered((24,108),[141,237]))

    def test_separation_and_ties(self):
        self.assertTrue(comparison([1,2],[3,4])['separable'])
        result = comparison([1,2],[2,3])
        self.assertFalse(result['separable'])
        self.assertEqual(result['concordance'],.875)
