import unittest

import torch

from batch_effects import trial
from collisions import audit, datasets, signatures, twins, UNKNOWN
from crossed import CompactReader, corpus


class CollisionTests(unittest.TestCase):
    def setUp(self):
        self.reader = CompactReader(corpus(), 1)

    def test_opposite_pairs(self):
        pairs = list(twins(UNKNOWN))
        for (s, a), (t, b) in zip(pairs[::2], pairs[1::2]):
            self.assertNotEqual(s, t)
            self.assertEqual(a ^ 1, b)
            x = self.reader.encode([[s, t]])
            torch.testing.assert_close(x[0, 0], x[0, 1])
        result = audit(pairs, self.reader.index)["results"]
        self.assertEqual(result["distinct"]["ceiling"], 1)
        self.assertEqual(result["single"]["lost_bits"], 1)

    def test_signatures_match_encoders(self):
        for name, samples in datasets():
            sentences = [s for s, _ in samples]
            x = self.reader.encode([sentences])[0]
            keys = [dict(signatures(s, self.reader.index)) for s in sentences]
            for mode in ("compact", "two", "remove"):
                self.reader.remove = mode == "remove"
                self.reader.two = mode == "two"
                for row, key in zip(self.reader.compact(x).tolist(), keys):
                    self.assertEqual(tuple(i for i in row if i >= 0), key[mode], name)

    def test_control_limits(self):
        data = dict(datasets())
        extra = audit(data["extra"], self.reader.index)["results"]
        self.assertEqual(extra["compact"]["ceiling"], 0.5)
        self.assertEqual(extra["two"]["ceiling"], 1)
        double = audit(data["double"], self.reader.index)["results"]
        self.assertEqual(double["two"]["ceiling"], 0.5)

    def test_batch_smoke(self):
        result = trial(140, 160, 161, steps=2)
        self.assertEqual(result["parameters"], 896)
        self.assertTrue(0 <= result["step_4"] <= 1)
