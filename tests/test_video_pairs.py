import unittest

import torch

from video_pairs import rank


class RankingTest(unittest.TestCase):
    def test_test_order_cannot_change_validation(self):
        pair = torch.eye(2, dtype=torch.double)
        rows = {'2015-09-23': pair, '2015-09-24': pair, '2015-09-25': pair.flip(0)}
        r = rank(rows)
        self.assertEqual((r['validation'], r['test']), (1., 0.))
        rows['2015-09-25'] = torch.ones_like(pair)
        tied = rank(rows)
        self.assertEqual(tied['test'], .5)
        self.assertEqual(r['margins']['2015-09-24'], tied['margins']['2015-09-24'])
