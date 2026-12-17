import unittest

import torch

from control_distance import matched, summarize


class DistanceTest(unittest.TestCase):
    def test_matched_filters(self):
        y = torch.zeros(50)
        y[20] = 1
        self.assertEqual(matched(y, [4000000], True)[0], [20])
        y[23:25] = 1
        self.assertNotIn(20, matched(y, [4000000, 4400000], True)[0])
        self.assertIn(20, matched(y, [4000000, 4400000], False)[0])
        y[32] = 1
        self.assertNotIn(20, matched(y, [], False)[0])

    def test_order_and_recent(self):
        mask = torch.zeros(50, dtype=torch.bool)
        mask[14] = True
        row = summarize(torch.arange(50).double(), [20], mask)
        self.assertEqual(row['before']['near'], 1.)
        self.assertEqual(row['after']['far'], 0.)
        self.assertEqual(row['after']['delta'], -6.)
        self.assertEqual(row['history'], [1, 1., 3, 1.])
