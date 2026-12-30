import unittest

import numpy as np

from nova_postcut16 import blur, compare


class PostcutTests(unittest.TestCase):
    def test_constant(self):
        image = np.full((48, 64), 38, np.int32)
        np.testing.assert_array_equal(blur(image), image)
        flag, rows = compare(np.stack([image, image]), 1)
        self.assertFalse(flag)
        self.assertTrue(all(v == 0 for row in rows.values() for v in row.values()))

    def test_same_choice(self):
        pair = np.random.default_rng(16).integers(256, size=(2, 48, 64), dtype=np.int32)
        flag, rows = compare(pair, 1)
        self.assertTrue(flag)
        self.assertEqual(rows["0"]["fallback"], 0.)
        for row in rows.values():
            self.assertEqual(row["fallback"], row["still"])
