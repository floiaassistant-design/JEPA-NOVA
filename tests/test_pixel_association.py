import unittest

import torch

from pixel_association import credit, detect, evaluate, render
from identity_crossing import Motion


class PixelTests(unittest.TestCase):
    def test_ties(self):
        r = credit(torch.zeros(5, 4), torch.zeros(5, 2, dtype=torch.long))
        self.assertEqual(r["identity"], .5)
        self.assertEqual(r["path"], .25)

    def test_detection_and_collisions(self):
        x, target = render(256, 42, True)
        _, idx, keep = detect(x)
        torch.testing.assert_close(idx[keep, 0, 0], target[keep, 0])
        self.assertTrue((idx[keep] == target[keep, :, None]).any(-1).all())
        x[:, 1] = 0
        x[:, 1, 0, 0] = 1.4
        r = evaluate(Motion(), x, target)
        self.assertEqual(r["abstentions"], len(x))
        self.assertFalse(r["gate"])

    def test_truth_only_scores(self):
        x, target = render(64, 97, False)
        m = Motion()
        a = evaluate(m, x, target)
        b = evaluate(m, x, target.flip(0))
        self.assertEqual(a["scores"]["joint"]["margin"], b["scores"]["joint"]["margin"])
