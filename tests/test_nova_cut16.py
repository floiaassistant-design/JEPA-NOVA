import unittest

import numpy as np

from nova_cut16 import collect, detect, summarize


class CutTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).integers(32, 224, (12, 24, 32),
                                                     dtype=np.int32).repeat(2, 1).repeat(2, 2)

    def test_equal_crop_pan(self):
        flags = detect(np.stack((self.x[0], np.roll(self.x[0], 4, axis=1))))
        self.assertTrue(flags["centered"][0])
        self.assertFalse(flags["shifted"][0])

    def test_no_future(self):
        frames = self.x.copy()
        changed = frames.copy()
        changed[6:] = frames[5]
        for k, v in detect(frames).items():
            np.testing.assert_array_equal(v[:5], detect(changed)[k][:5])

    def test_fallback_only_after(self):
        frames = self.x[[0, 0, 1, 1, 1]]
        rows, _ = collect(frames, [2])
        np.testing.assert_array_equal(rows[:, -1], [0, 1, 0])
        result = summarize(rows)
        self.assertEqual(result["after"]["shifted"], 0.)
        self.assertGreater(result["other"]["shifted"], 0.)
        self.assertEqual(result["other"]["shifted"], result["other"]["blend"])

    def test_light(self):
        self.assertFalse(detect(np.stack((self.x[0], self.x[0]+30)))["shifted"][0])
