import unittest

import numpy as np

from nova_contrast14 import scores
from nova_stream14 import confirm, metrics, rolling, streams, trial


class StreamTest(unittest.TestCase):
    def test_rolling_matches_windows_and_ignores_future(self):
        obs, p, _, _ = streams(11, 3, 16, .95, .7)
        values = rolling(obs, p)
        self.assertEqual(values.shape, (16, 85, 10))
        for t in range(85):
            expected = scores(obs[:, t:t+12], p)["increments"]
            np.testing.assert_allclose(values[:, t], expected, atol=1e-12)
        obs[:, 40:] = np.nan
        np.testing.assert_allclose(rolling(obs, p)[:, :29], values[:, :29])

    def test_confirmation_resets(self):
        labels = np.array([[0, 0, 1, 1, 1, 1, -1, 1, 1, 1]])
        np.testing.assert_array_equal(confirm(labels, 1), labels)
        np.testing.assert_array_equal(confirm(labels, 3), [[-1,-1,-1,-1,1,1,-1,-1,-1,1]])

    def test_onset_and_censoring(self):
        labels = np.full((4, 85), -1)
        labels[0, 12:14] = 0
        labels[1, 36] = 0
        labels[2, 37] = 0
        labels[3, 15] = 1
        result = metrics(labels, np.full(4, 24), np.zeros(4, dtype=int), True)
        self.assertEqual(result, dict(pre=.25, by12=.25, by24=.5, median=24.5, p90=25.))

    def test_matched_prefix(self):
        a, _, onset, _ = streams(4, 1, 32, .5, 0.)
        b = streams(4, 1, 32, .5, 1.)[0]
        before = np.arange(96)[None, :] < onset[:, None]
        np.testing.assert_array_equal(a[before], b[before])
        self.assertFalse(np.array_equal(a, b))
        self.assertEqual(trial(1, 16, 32), trial(1, 16, 32))
