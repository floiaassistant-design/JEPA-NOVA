import unittest

import numpy as np

from nova_real18 import LocalTrack, match, signatures


class RealTrackTests(unittest.TestCase):
    def test_motion_and_border(self):
        image = np.random.default_rng(42).integers(256, size=(96, 96), dtype=np.uint8)
        for alpha in (0, .25):
            tracker = LocalTrack(image, (28, 40), alpha)
            moved = np.roll(image, (10, -4), axis=(0, 1))
            self.assertEqual(tracker.step(moved).tolist(), [24, 50])
            self.assertEqual(tracker.model.nbytes, 576)
        with self.assertRaises(ValueError):
            LocalTrack(image, (23, 40))

    def test_flat_field(self):
        blank = np.zeros((96, 96), dtype=np.uint8)
        tracker = LocalTrack(blank, (48, 48), .25)
        self.assertEqual(tracker.step(blank).tolist(), [48, 48])
        sig = signatures(blank, [(24, 24), (72, 72)])
        self.assertFalse(any(row["accepted"] for row in match(sig, sig)))

    def test_permutation(self):
        image = np.random.default_rng(7).integers(256, size=(96, 96), dtype=np.uint8)
        sig = signatures(image, [(24, 24), (72, 72)])
        self.assertEqual([r["correct"] for r in match(sig, sig)], [1, 1])
        self.assertEqual([r["correct"] for r in match(sig, sig[::-1])], [0, 0])
