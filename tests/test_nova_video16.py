import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nova_video16 import crop, decode, evaluate, predict


class VideoTests(unittest.TestCase):
    def test_exact_translation(self):
        for h in (36, 48):
            x = np.random.default_rng(42).integers(256, size=(h, 64), dtype=np.int32)
            y = np.roll(x, (2, -3), (0, 1))
            z = np.roll(y, (2, -3), (0, 1))
            out = predict(x, y)
            for name in ("local", "global_shift"):
                np.testing.assert_array_equal(out[name], crop(z))

    def test_tie(self):
        current = np.arange(48*64, dtype=np.int32).reshape(48, 64) % 256
        for image in predict(current*0, current).values():
            np.testing.assert_array_equal(image, crop(current))

    def test_static(self):
        scores = evaluate(np.zeros((12, 36, 64), np.int32), 3)
        self.assertEqual(scores["count"], 6)
        self.assertEqual(scores["local"]["mse"], 0)
        self.assertIsNone(scores["local"]["gain"])

    def test_source_guard(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"flower.mp4"
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                decode(path)
