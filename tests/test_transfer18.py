import unittest

import numpy as np

from nova_transfer18 import associate, detect, episode, hit


class TransferTests(unittest.TestCase):
    def test_signed_and_absolute(self):
        empty = np.full((100, 160, 3), 200, np.uint8)
        frame = empty.copy()
        for x in (20, 100):
            frame[30:61, x:x+31] -= 50
        result = detect(frame, empty)
        self.assertTrue(hit(result['absolute'], [[35, 45], [115, 45]]))
        self.assertEqual(len(result['positive']), 0)
        self.assertEqual(len(result['strong']), 0)

    def test_missing_and_false_regions(self):
        for count in (0, 1, 3):
            self.assertFalse(hit(np.zeros((count, 2)), np.zeros((2, 2))))

    def test_no_identity_in_order(self):
        for swap in (True, False):
            frames, empty, _ = episode(np.random.default_rng(42), swap, False)
            choices, _, _, gap = associate(frames, empty)
            self.assertEqual(gap, 6)
            self.assertEqual(choices['local'], swap)
            self.assertIsNone(associate(frames[:-1], empty))

    def test_indistinguishable(self):
        frames, empty, _ = episode(np.random.default_rng(42), True, True)
        self.assertIsNone(associate(frames, empty)[0]['local'])

    def test_rotation_pairs(self):
        def render(rotation):
            return episode(np.random.default_rng(47), True, False, rotation)[0]
        a, b = render(True), render(False)
        np.testing.assert_array_equal(a[:-1], b[:-1])
        self.assertFalse(np.array_equal(a[-1], b[-1]))
