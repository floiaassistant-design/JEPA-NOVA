import unittest

import numpy as np

from nova_duration14 import DURATIONS, evaluate, streams, trial
from nova_veto14 import evaluate as previous


class DurationTests(unittest.TestCase):
    def test_paired_stop(self):
        def sample(d):
            return streams(42, 11, 64, .95, .7, return_target=True, onset_stop=48, duration=d)
        obs, p, onset, group, target = sample(None)
        for d in DURATIONS:
            other, q, t, g, y = sample(d)
            for x, z in ((p, q), (t, onset), (group, g), (target, y)):
                np.testing.assert_array_equal(x, z)
            before = np.arange(96) < t[:, None]+d
            np.testing.assert_array_equal(obs[before], other[before])
            self.assertTrue((obs[~before] != other[~before]).any())
            self.assertTrue((t+d+12 <= 96).all())

    def test_same_window(self):
        data = streams(77, 12, 32, .5, 1., return_target=True, onset_stop=48, duration=24)
        limits = dict(short=1., long=1., union=.5)
        model = np.eye(2)
        self.assertEqual(evaluate(data, limits, model, DURATIONS)["24"],
                         previous(data, limits, model, True)["early"])

    def test_gaps(self):
        result = trial(4, 12, 32, 64)
        cells = [r["partial"]["stopped"][str(d)] for r in result["results"] for d in DURATIONS]
        self.assertEqual(len(cells), 9)
        self.assertAlmostEqual(result["gaps"]["partial:stopped"],
                               sum(c["checked"]["gain"]-c["decay"]["gain"] for c in cells)/9)
