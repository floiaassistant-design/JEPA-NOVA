import unittest

import torch

from close_hits import alarms, evaluate
from symmetric_hits import triplet


class CloseTest(unittest.TestCase):
    def test_alarm_refractory_and_prefix(self):
        flags = [False]+[True]*12
        self.assertEqual(alarms(flags), [1, 6, 11])
        self.assertEqual(alarms(flags[:6]), [1])
        self.assertEqual(alarms([False]*20), [])

    def test_close_only(self):
        self.assertEqual(triplet([5.0], 80, range(6, 10)), [44, 50, 56])
        self.assertIsNone(triplet([5.0], 54, range(6, 10)))

    def test_windows_and_alarms_have_different_counts(self):
        y = torch.tensor([0., 1., 0., 0., 0., 0.])
        x = {'local': torch.ones_like(y)}
        valid = [({'local': torch.zeros_like(y)}, y)]
        result = evaluate(lambda v: v, valid, {'film': (x, y, [20, 21, 22])}, 'local')
        self.assertEqual(result['recall'], 1.)
        self.assertEqual(result['films']['film']['fp'], 5)
        self.assertEqual((result['false'], result['alerts']), (2, 2))
