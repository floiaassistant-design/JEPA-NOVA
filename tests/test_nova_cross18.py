import unittest

import numpy as np

from nova_cross18 import dense, foreground, regions, compare


class CrossingTests(unittest.TestCase):
    def test_signed_contrast(self):
        base = np.full((1, 3, 3), 100, np.uint8)
        image = np.array([[[0, 0, 0], [100, 135, 100], [134, 100, 100]]], np.uint8)
        self.assertEqual(foreground(image, base).tolist(), [[True, True, False]])
        self.assertEqual(foreground(image, base, True).tolist(), [[False, True, False]])

    def test_box_counts(self):
        mask = np.random.default_rng(42).random((44, 37)) < .83
        padded = np.pad(mask, 7)
        expected = np.lib.stride_tricks.sliding_window_view(padded, (15, 15)).mean((2, 3))
        np.testing.assert_array_equal(dense(mask), mask & (expected >= .75))

    def test_merge_and_missing(self):
        mask = np.zeros((60, 110), bool)
        mask[10:31, 10:35] = mask[30:51, 70:95] = True
        self.assertEqual(regions(mask).tolist(), [[22, 20], [82, 40]])
        mask[20:40, 35:70] = True
        self.assertEqual(len(regions(mask)), 1)
        self.assertEqual(compare({}, {204: regions(mask)}, 204), {"state": "missing"})
