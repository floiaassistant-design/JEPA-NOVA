import unittest

from visual_weight import calibrate, folds


class WeightTests(unittest.TestCase):
    def test_bounds_and_ratio(self):
        for dot, power, expected in [(0, 0, 0), (-1, 2, 0), (3, 2, 1), (1, 2, .5)]:
            self.assertEqual(calibrate([dict(dot=dot, power=power)]), expected)
        self.assertEqual(calibrate([dict(dot=1, power=1), dict(dot=0, power=3)]), .25)

    def test_dates(self):
        names = ["2015-10-03-a", "2015-10-03-b", "2015-10-04-c"]
        seen = []
        for train, held in folds(names):
            self.assertFalse({x[:10] for x in train} & {x[:10] for x in held})
            seen.extend(held)
        self.assertCountEqual(names, seen)
