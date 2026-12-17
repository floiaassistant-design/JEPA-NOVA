import unittest

from alarm_normalization import tail, grouped_curve, VALID, TEST
from independent_rhythm import TRAIN, VALID as OLD_VALID, TEST as OLD_TEST


class AlarmNormalizationTest(unittest.TestCase):
    def test_tail_causal_and_flat(self):
        scores=[float(i%7) for i in range(100)]
        self.assertEqual(tail(scores)[:40],tail(scores[:40]))
        self.assertEqual(tail([1.]*100),[-11.]*100)
        self.assertTrue(all(-11<=x<=10 for x in tail(scores)))

    def test_grouped_budget(self):
        groups={'clean':[([0.]*60,[])],
                'combined':[([1.]*60,[])]}
        a=grouped_curve(groups,budgets=(5,10))
        for b,v in a.items():
            for row in v['regimes'].values():
                self.assertLessEqual(600*row['false'],int(b)*row['windows'])
        self.assertFalse(set(VALID+TEST)&set(TRAIN+OLD_VALID+OLD_TEST))
        self.assertFalse(set(VALID)&set(TEST))
