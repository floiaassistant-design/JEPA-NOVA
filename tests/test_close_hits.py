import unittest

from close_hits import alarms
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
