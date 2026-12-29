import unittest

import numpy as np

from nova_contrast14 import scores
from nova_flux14 import cutoffs, metrics, rolling, streams, trial
from nova_stream14 import trial as baseline


class FluxTest(unittest.TestCase):
    def test_long_alignment(self):
        obs, p, _, _ = streams(44, 2, 8, .95, .7)
        values = rolling(obs, p, 18)
        self.assertEqual(values.shape, (8, 79, 10))
        for t in range(79):
            np.testing.assert_allclose(values[:, t], scores(obs[:, t:t+18], p)["increments"],
                                       atol=1e-12)
        labels = np.full((2, 79), -1)
        labels[0, 7] = labels[1, 6] = 1
        r = metrics(labels, np.array([24, 24]), np.ones(2), True, 18)
        self.assertEqual((r["pre"], r["by24"], r["median"]), (.5, .5, 13))

    def test_calibration_and_reference(self):
        result = trial(4, 16, 32)
        ref = baseline(4, 16, 64)
        self.assertEqual(result["thresholds"]["confirmed"], ref["cutoff"])
        for row, original in zip(result["results"], ref["results"]):
            for m in row:
                self.assertEqual(row[m]["confirmed"], original[m][1])
        self.assertEqual(cutoffs(4, 32), cutoffs(4, 32))
