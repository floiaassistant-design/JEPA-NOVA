import unittest

import numpy as np

from nova_cross19 import associate, EPISODES
from nova_follow19 import ColorTrack, feature
from nova_search19 import STORE, colors, distinct, search


class CrossingTests(unittest.TestCase):
    def test_order_and_margin(self):
        for name, (_,times,left,right) in (EPISODES | STORE).items():
            self.assertLess(left[0][0],right[0][0])
            self.assertGreater(right[1][0]-left[1][0],16)
            self.assertGreater(abs(left[2][0]-right[2][0]),16)
            self.assertEqual(left[2][0]>right[2][0],name.startswith('C'))
            self.assertEqual(times[3]-times[2],6)

    def test_swap(self):
        rgb = np.zeros((96,160,3),np.uint8)
        rgb[:,80:] = [160,150,120]
        xy = np.array([[40,48],[120,48]])
        result = associate(rgb,rgb[:,::-1],xy,xy)['choices']
        self.assertEqual(result['color'],1)
        self.assertEqual(result['position'],0)
        self.assertIsNone(result['mirror'])

    def test_distinct_optimum(self):
        rng = np.random.default_rng(42)
        for _ in range(50):
            costs = rng.integers(0,10,(2,6)).astype(float)
            i,j = distinct(costs)
            self.assertNotEqual(i,j)
            self.assertEqual(costs[0,i]+costs[1,j],
                             min(costs[0,x]+costs[1,y] for x in range(6) for y in range(6) if x!=y))

    def test_features_match(self):
        frame = np.random.default_rng(42).integers(0,256,(100,140,3),dtype=np.uint8)
        xy = np.array([[24,24],[116,76]])
        np.testing.assert_array_equal(feature(frame,xy,'median'),colors(frame,xy,8))
        result = search(frame,frame,xy,xy,4)
        np.testing.assert_array_equal(result['motion'][0],xy[0])

    def test_flat_track(self):
        frame = np.full((100,140,3),128,np.uint8)
        for mode in ('median','grid'):
            track = ColorTrack(frame,[24,24],mode)
            np.testing.assert_array_equal(track.step(frame),[24,24])

    def test_injective_coverage(self):
        from nova_recall19 import coverage, grid
        targets = np.array([[0,0],[2,0]])
        self.assertEqual(coverage(targets, np.array([[1,0]]), 1), 1)
        self.assertEqual(coverage(targets, np.array([[1,0],[0,0]]), 1), 2)
        for n in range(10):
            self.assertEqual(grid(n).shape, (n,2))
