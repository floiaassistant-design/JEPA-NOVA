import unittest

import numpy as np

from nova_phase16 import compare


class PhaseTests(unittest.TestCase):
    def test_unequal_counts(self):
        frames = np.random.default_rng(16).integers(256, size=(11, 36, 64), dtype=np.int32)
        rows = compare(frames)
        self.assertEqual([r["count"] for r in rows.values()], [4, 3, 7])
