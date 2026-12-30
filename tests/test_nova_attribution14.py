import unittest

import numpy as np

from nova_attribution14 import interventions, MEMBERS, trial


class AttributionTests(unittest.TestCase):
    def test_reset_current_and_later(self):
        labels = np.full((3, 25), -1)
        labels[:, 0] = 0
        labels[0, 3] = labels[1, 1] = 1
        labels[1, 4] = 2
        arms, counts = interventions(labels, np.tile(np.arange(-1, 24), (3, 1)), np.ones(3, int))
        self.assertEqual(counts, dict(total=3, eligible=2, stable=1, competing=1))
        self.assertTrue((arms["decay"][0, 1] > 1).any())
        self.assertTrue((arms["reset"][0, 1] == 1).all())
        np.testing.assert_array_equal(arms["reset"][1, 1], 1+2*MEMBERS[1])
        for name in ("wait", "bridge", "reset"):
            np.testing.assert_array_equal(arms[name][0, 3:], arms["decay"][0, 3:])
        self.assertTrue((arms["wait"][2] == 1).all())
        np.testing.assert_array_equal(arms["bridge"][2], arms["oracle"][2])

    def test_rank_cutoff(self):
        labels = np.full((2, 24), -1)
        labels[0, 18] = labels[1, 19] = 0
        age = np.tile(np.arange(24), (2, 1))
        self.assertEqual(interventions(labels, age, np.zeros(2, int))[1]["eligible"], 1)
        self.assertEqual(interventions(labels, age, np.ones(2, int))[1]["eligible"], 0)

    def test_reference(self):
        from nova_switch14 import trial as reference
        args = (3, 16, 32, 64)
        for a, b in zip(trial(*args)["results"], reference(*args)["results"]):
            for key in a:
                for arm in ("base", "decay"):
                    self.assertEqual(a[key]["full"][arm]["mse"], b[key]["full"][arm]["mse"])
