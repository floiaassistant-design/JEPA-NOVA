import unittest

from phase_hits import calibrate, covered, match


class EventTest(unittest.TestCase):
    def test_support(self):
        self.assertEqual(covered([1.999, 2., 2.299, 2.3], 2), [2000000, 2299000])

    def test_exclusive_end_and_one_to_one(self):
        self.assertEqual(match([0], [2200000]), [])
        self.assertEqual(match([0, 1], [2150000]), [150000])
        self.assertEqual(match([0, 5], [2000000, 2001000, 2500000]), [0, 0])

    def test_budget_and_silence(self):
        a = calibrate([([.9, .8], [])])
        self.assertGreater(a['cut'], .9)
        b = calibrate([([.9]+[0.]*59, [2050000])])
        self.assertEqual((b['tp'], b['false'], b['cut']), (1, 0, .9))
