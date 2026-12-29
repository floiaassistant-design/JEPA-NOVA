import unittest

import numpy as np

from nova_decay14 import divisors, trial
from nova_reversible14 import trial as reference


class DecayTest(unittest.TestCase):
    def test_half_life_and_expiry(self):
        labels = np.array([[-1, 0, -1, -1, -1, -1, -1, -1, 9]])
        d = divisors(labels)
        np.testing.assert_array_equal(d["six"] > 1, d["decay"] > 1)
        np.testing.assert_allclose(d["decay"][0, [0, 1, 3, 5, 7, 8], 0], [1, 3, 2, 1.5, 1, 1])
        self.assertEqual(d["decay"][0, 8, 4], 3)
        for t in range(1, labels.shape[1]):
            np.testing.assert_array_equal(d["decay"][:, :t], divisors(labels[:, :t])["decay"])

    def test_matched_reference(self):
        a, b = trial(6, 16, 32, 64), reference(6, 16, 32, 64)
        for row, ref in zip(a["results"], b["results"]):
            for mode in ("partial", "copies"):
                for regime in ("persistent", "temporary"):
                    for period, scores in row[mode][regime].items():
                        for arm in ("base", "instant", "six"):
                            self.assertEqual(scores[arm]["mse"],
                                             ref[mode][regime][period][arm]["mse"])
