import unittest

import numpy as np

from nova_cross18 import foreground
from nova_fast19 import cropped, fast, forecast
from nova_propose19 import features
from nova_track19 import follow, neighborhood, score, templates


class TrackerChecks(unittest.TestCase):
    def test_exact_grid_rows(self):
        rng = np.random.default_rng(42)
        image,past = rng.integers(0,256,(2,360,640,3),dtype=np.uint8)
        full = features(image,foreground(image,past))
        for center in [(4,4),(150,135),(635,355),(100,356),(628,12)]:
            ids = neighborhood(center)
            np.testing.assert_array_equal(cropped(image,past,ids),full[ids])

    def test_gap_and_causality(self):
        image = np.zeros((360,640,3),np.uint8)
        frames = {t:image for t in range(-6,3)}
        frames[10] = image
        point = [100,100]
        reference = follow(frames,point,'local')
        short = fast({t:f for t,f in frames.items() if t<10},point)
        path = fast(frames,point)
        self.assertEqual(set(path),{0,1,2,10})
        for t in path:
            np.testing.assert_array_equal(path[t],reference[t])
            if t<10:
                np.testing.assert_array_equal(path[t],short[t])

    def test_flat_border(self):
        image = np.full((360,640),45,np.uint8)
        desc = templates(image,np.array([[4,4],[636,356]]))
        self.assertEqual(desc.shape,(2,144))
        self.assertFalse(desc.any())

    def test_forecast(self):
        history = [[3*t,100-2*t] for t in range(5)]
        result = forecast(history)
        for key in ('linear','robust'):
            np.testing.assert_allclose(result[key],[24,84])
        history[-1] = [120,-200]
        np.testing.assert_allclose(forecast(history)['robust'],[24,84])

    def test_gap_has_no_invented_position(self):
        path = {t:np.array([t,t]) for t in (0,4,8,16,20,24)}
        result = score(path,[[4*i,4*i] for i in range(7)])
        self.assertEqual(result['hits'][12],5)
        self.assertNotIn(20,result['future'])
