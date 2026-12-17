import unittest

from phase_hits import calibrate
from rank_alerts import transform
from rhythm_ablation import curve, measures, summarize


class RhythmAblationTest(unittest.TestCase):
    def test_budget_and_reference(self):
        rows = [([float(i % 17) for i in range(120)], [2500000, 7100000]),
                ([float(i % 9) for i in range(90)], [2800000])]
        for rule in ('raw', 'rank'):
            valid = [(transform(s, rule), h) for s, h in rows]
            floor = 0. if rule == 'rank' else None
            cuts = curve(valid, floor=floor)
            ref = calibrate(valid, floor=floor)
            for key in ('cut', 'tp', 'false', 'windows'):
                self.assertEqual(cuts['10'][key], ref[key])
            for budget in (5, 10, 20):
                row = cuts[str(budget)]
                self.assertLessEqual(600*row['false'], budget*row['windows'])
            self.assertLessEqual(cuts['5']['tp'], cuts['20']['tp'])

    def test_flat_rank_and_quiet(self):
        scores = transform([0.]*60, 'rank')
        cut = curve([(scores, [])], floor=0.)['10']['cut']
        self.assertEqual(measures(scores, [], set(range(60)), cut),
                         dict(tp=0, false=0, quiet=0, silent=1))
        self.assertEqual(measures([1.]*12, [2000000], {5, 10}, 1.),
                         dict(tp=1, false=2, quiet=2, silent=0))

    def test_rank_is_causal_for_all_arms(self):
        for scores in (list(range(30)), [i % 7 for i in range(30)]):
            self.assertEqual(transform(scores, 'rank'),
                             transform(scores+[10000], 'rank')[:-1])
