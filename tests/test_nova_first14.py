import unittest

import numpy as np

from nova_contrast14 import scores
from nova_first14 import ARMS, alarms, aligned, first, streams, trial


class FirstAlarmTest(unittest.TestCase):
    def test_alignment_and_future(self):
        obs, p, _, _ = streams(50, 1, 8, .95, .7)
        values = aligned(obs, p)
        for arm, w in (("short", 12), ("long", 18)):
            self.assertEqual(values[arm].shape, (8, 79, 10))
            for t in (17, 42, 95):
                expected = scores(obs[:, t+1-w:t+1], p)["increments"]
                np.testing.assert_allclose(values[arm][:, t-17], expected, atol=1e-12)
        obs[:, 43:] = np.nan
        for arm, value in aligned(obs, p).items():
            np.testing.assert_allclose(value[:, :26], values[arm][:, :26])

    def test_first_is_blocking_and_inclusive(self):
        labels = np.full((6, 79), -1)
        labels[0, 6:8] = 0
        labels[1, 7:9] = [1, 0]
        labels[2, 7] = labels[3, 30] = labels[4, 31] = 0
        r = first(labels, np.full(6, 24), np.zeros(6, dtype=int))
        self.assertEqual(r, dict(first12=1/6, first24=2/6, early=1/6, wrong=1/6,
                                 absent=2/6, first_median=25.))

    def test_joint_threshold_and_tie(self):
        values = {"short": np.array([[[.4, .9], [.6, .9], [.2, .2]]]),
                  "long": np.array([[[.9, .4], [.9, .5], [.8, .6]]])}
        labels = alarms(values, dict(short=1., long=1., union=.5))
        np.testing.assert_array_equal(labels["union"], [[1, -1, 0]])

    def test_replay_and_accounting(self):
        result = trial(5, 16, 32)
        self.assertEqual(result, trial(5, 16, 32))
        for row in result["results"]:
            for arm in ARMS:
                r = row["partial"][arm]
                self.assertEqual(r["first24"] + r["early"] + r["wrong"] + r["absent"], 1.)
                self.assertLessEqual(r["first24"], r["by24"])
