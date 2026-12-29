import unittest

import numpy as np

from nova_persistence14 import trial
from nova_sudden14 import MEMBERS, scene


class PersistenceTest(unittest.TestCase):
    def test_persistent_group(self):
        _, obs, _, _, group = scene(42, 8, 128, "serial_copies")
        residual = obs - obs.mean(axis=2, keepdims=True)
        self.assertGreater(np.corrcoef(residual[:, 1:].ravel(),
                                       residual[:, :-1].ravel())[0, 1], .75)
        for i, mask in enumerate(MEMBERS[group]):
            a = obs[i][:, mask] - obs[i][:, mask][:, :1]
            self.assertLessEqual(np.linalg.matrix_rank(a.transpose(0, 2, 1).reshape(-1, 3), tol=1e-10), 1)

    def test_paired_arms(self):
        rows = trial(9, 128, 64)["results"]
        for mode, r in rows["mixed"].items():
            for metric in ("base", "oracle"):
                self.assertEqual(r["mse"][metric], rows["original"][mode]["mse"][metric])
