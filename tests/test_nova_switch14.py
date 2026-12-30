import unittest

import numpy as np

from nova_switch14 import MEMBERS, streams, trial, aligned


class SwitchTests(unittest.TestCase):
    def test_paired_prefix_and_overlap(self):
        for ar in (0., .95):
            def sample(k):
                return streams(123, 10, 64, ar, .7, return_target=True, onset_stop=48, overlap=k)
            x, p, onset, group, y = sample(None)
            for k in (1, 2):
                z, q, t, (old, new), target = sample(k)
                for a, b in ((p, q), (t, onset), (group, old), (target, y)):
                    np.testing.assert_array_equal(a, b)
                self.assertTrue(((MEMBERS[old] & MEMBERS[new]).sum(1) == k).all())
                before = np.arange(96) < t[:, None]+24
                np.testing.assert_array_equal(x[before], z[before])
                self.assertTrue((x[~before] != z[~before]).any())
                for key, scores in aligned(z, q).items():
                    mask = before[:, 17:]
                    np.testing.assert_array_equal(scores[mask], aligned(x, p)[key][mask])

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            streams(3, 10, 8, 0., .7, return_target=True, overlap=3)

    def test_metrics(self):
        row = trial(9, 16, 32, 64)["results"][0]
        for key in ("partial1", "partial2", "copies1", "copies2"):
            data = row[key]
            self.assertLessEqual(data["alarm"]["by12"], data["alarm"]["by24"])
            for arm, scores in data["full"].items():
                self.assertAlmostEqual(scores["mse"], sum(data[w][arm]["mse"]
                                       for w in ("early", "late"))/2)
                self.assertLessEqual(scores["penalty"], data["full"]["six"]["penalty"])
            self.assertEqual(data["full"]["base"]["penalty"], 0.)
