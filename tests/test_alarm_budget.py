import unittest

from alarm_budget import thresholds
from phase_hits import calibrate


class BudgetTest(unittest.TestCase):
    def test_short_date_does_not_hide_behind_long_date(self):
        a = [([.9]+[0.]*29, [])]
        b = [([.8]+[0.]*89, [2050000])]
        cuts = thresholds([a, b], [10, 20])
        self.assertEqual(cuts['pooled_10'], calibrate(a+b)['cut'])
        self.assertEqual(cuts['pooled_10'], .8)
        self.assertGreater(cuts['each_10'], .9)
        self.assertEqual(cuts['each_20'], .8)

    def test_no_signal(self):
        cuts = thresholds([[([.3]*80, [])]], [5, 10, 20])
        self.assertTrue(all(c > .3 for c in cuts.values()))
