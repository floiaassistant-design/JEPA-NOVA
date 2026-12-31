import unittest

import numpy as np

from nova_localize19 import geometry, peaks, shift, translation
from nova_propose19 import features, fit, split, stats
from nova_union19 import complete


class LocalizationTests(unittest.TestCase):
    def test_signed_translation_and_invalid_edges(self):
        image = np.random.default_rng(42).integers(0,256,(128,160),dtype=np.uint8)
        out, valid = shift(image,-7,4)
        self.assertEqual(translation(image,out),(-7,4))
        self.assertFalse(valid[:4].any())
        self.assertFalse(valid[:,-7:].any())
        self.assertFalse(out[~valid].any())

    def test_one_box_two_centres(self):
        mask = np.zeros((120,120),bool)
        mask[30:90,30:90] = True
        row = geometry(mask,np.array([[45,45],[70,70],[95,95]]))
        self.assertEqual((row['inside'],row['distinct']),(2,1))
        self.assertAlmostEqual(row['area'],.25)
        self.assertEqual(geometry(~np.ones_like(mask),np.array([[40,40]]))['distinct'],0)

    def test_peak_suppression(self):
        mask = np.zeros((120,168),bool)
        self.assertEqual(len(peaks(mask,8)),0)
        mask[:48,:48] = True
        mask[64:112,96:144] = True
        np.testing.assert_array_equal(peaks(mask,2),[[24,24],[120,88]])

    def test_ridge_matches_direct_fit(self):
        rng = np.random.default_rng(23)
        x,y = rng.normal(size=(80,6)),rng.random(80)
        w,b = fit([stats(x[:40],y[:40]),stats(x[40:],y[40:])],6)
        mass = 1+30*y
        mass /= mass.sum()
        z = x-mass@x
        z /= np.sqrt(mass@(z*z))
        direct = np.linalg.solve((z.T*mass)@z+.1*np.eye(6),(z.T*mass)@y)
        np.testing.assert_allclose(x@w+b,z@direct+mass@y,atol=1e-10)

    def test_clip_exclusion_and_no_motion_leak(self):
        self.assertEqual(split(['H8','H26','W8'],'H'),['W8'])
        rgb = np.zeros((360,640,3),np.uint8)
        x = features(rgb,np.ones((360,640),bool))
        self.assertEqual(x.shape,(3600,125))
        self.assertFalse(x[:,:100].any())
        self.assertTrue((x[:,100:]==1).all())

    def test_union_budget(self):
        initial = np.array([[10,10],[100,100]])
        points = complete(initial,np.array([[x,10] for x in range(34,400,30)]))
        self.assertEqual(len(points),8)
        np.testing.assert_array_equal(points[:2],initial)
        self.assertEqual(points[2,0],64)
