import unittest

import numpy as np

from nova_impact14 import predict
from nova_reversible14 import MEMBERS, combine, policies, streams, trial


class ReversibleTest(unittest.TestCase):
    def test_expiry_and_replacement(self):
        labels = np.array([[-1, 0, -1, 4, -1, -1, -1, -1, -1, -1, 2]])
        states = policies(labels)
        np.testing.assert_array_equal(states["six"], [[-1, 0, 0, 4, 4, 4, 4, 4, 4, -1, 2]])
        for t in range(1, labels.shape[1]+1):
            for a, state in policies(labels[:, :t]).items():
                np.testing.assert_array_equal(state, states[a][:, :t])

    def test_locked_reference(self):
        labels = np.array([[-1, 0, 4, -1], [-1, -1, -1, -1]])
        obs = np.arange(80.).reshape(2, 4, 5, 2)
        p = np.ones((2, 5))
        state = policies(labels)["locked"]
        mask = MEMBERS[state] & (state >= 0)[..., None]
        np.testing.assert_allclose(combine(obs, p[:, None]/(1+2*mask)),
                                   predict(obs, p, labels, np.eye(2)))

    def test_paired_streams(self):
        args = (3, 10, 64, .95, .7)
        a = streams(*args, onset_stop=48, return_target=True)
        b = streams(*args, onset_stop=48, return_target=True, duration=24)
        for x, y in zip(a[1:], b[1:]):
            np.testing.assert_array_equal(x, y)
        before = np.arange(96)[None, :] < a[2][:, None]+24
        np.testing.assert_array_equal(a[0][before], b[0][before])
        self.assertFalse(np.array_equal(a[0][~before], b[0][~before]))

    def test_equal_initial_period(self):
        for row in trial(2, 16, 32, 64)["results"]:
            for mode in ("partial", "copies"):
                self.assertEqual(row[mode]["persistent"]["initial"],
                                 row[mode]["temporary"]["initial"])
