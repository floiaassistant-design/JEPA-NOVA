import unittest

import numpy as np

from nova_suffix14 import ARMS, scene, suffix, trial


class SuffixTest(unittest.TestCase):
    def test_same_target_and_last_observation(self):
        data = scene(21, 12, 32, "copies", steps=12, ar=.95)
        short = suffix(data, 4)
        for index in (1, 3):
            np.testing.assert_array_equal(short[index], data[index][:, 8:])
        for index in (0, 2, 4):
            self.assertIs(short[index], data[index])

    def test_matched_reference(self):
        r = trial(2, 64, 32)
        for row in r["results"]:
            for mode in row.values():
                self.assertEqual(len({mode[a]["base"] for a in ARMS}), 1)
        self.assertEqual(r, trial(2, 64, 32))
