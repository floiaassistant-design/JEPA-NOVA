import unittest

from phase_hits import calibrate
from rank_alerts import transform


class RankTest(unittest.TestCase):
    def test_strict_prefix(self):
        scores = list(range(10))+[5., 11.]
        for mode in ('rank', 'record'):
            out = transform(scores, mode)
            self.assertEqual(out[:10], [-1.]*10)
            self.assertEqual(out[10], .5)
            self.assertEqual(out, transform(scores+[100.], mode)[:-1])
        self.assertEqual(transform(scores, 'rank')[-1], 1.)
        self.assertGreater(transform(scores, 'record')[-1], 1.)

    def test_flat_and_forgetting(self):
        self.assertEqual(transform([0.]*60, 'rank'), [-1.]*60)
        self.assertEqual(transform([100.]+list(range(51)), 'rank')[-1], 1.)
        self.assertGreaterEqual(calibrate([([-1.]*12, [2000000])], floor=0.)['cut'], 0.)
