import unittest
import zlib

import numpy as np

from nova_bench18 import infer, metrics, score, sequence
from nova_identity17 import assignments
from nova_visual import Tracker, describe, locate, mirror_scores
from nova_window17 import shift


class VisualTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.frames, self.truth = sequence(self.rng, "distinct", 6, True, "clean")
        self.packets = [zlib.compress(x.tobytes()) for x in self.frames]

    def test_exact_descriptor_equivalence(self):
        patches = []
        signatures = []
        for image in self.frames[[1, 9]]:
            points = locate(image)
            patches.append(np.stack([image[y-6:y+6, x-6:x+6] for y, x in points]))
            signatures.append(describe(image, points))
        ref = assignments(*(p[None].astype(float) for p in patches))
        np.testing.assert_allclose(mirror_scores(*signatures), ref["mirror"][0], atol=1e-12)

    def test_tracking_and_next_step(self):
        tracker = Tracker()
        output = [tracker.step(x) for x in self.frames]
        self.assertEqual([x["state"] for x in output], ["observing"]*2+["missing"]*7+["matched"])
        self.assertEqual(output[-1]["forced_swap"], 1)
        self.assertEqual([x[1] for x in output[-1]["forced_next"]], [70., 10.])
        self.assertIsNone(tracker.signature)
        self.assertEqual(output[-1], infer(self.packets, "appearance"))

    def test_no_future_input(self):
        result = infer(self.packets, "combined")
        self.truth["future"][:] = -100
        self.truth["swap"] = 0
        self.assertEqual(result, infer(self.packets, "combined"))
        self.assertFalse(score(result, self.truth)["correct"])

    def test_missing_counts_against_yield(self):
        frames, truth = sequence(self.rng, "distinct", 6, True, "missing")
        tracker = Tracker()
        for x in frames:
            result = tracker.step(x)
        row = metrics([score(result, truth)])
        self.assertEqual(row["missed_objects"], 1)
        self.assertEqual(row["no_match"], 1)
        self.assertEqual(row["yield_rate"], 0)
        self.assertIsNone(row["precision"])

    def test_expiry(self):
        tracker = Tracker(max_gap=2)
        for x in self.frames[:5]:
            result = tracker.step(x)
        self.assertEqual(result["state"], "expired")
        self.assertIsNone(tracker.last)
        self.assertEqual(tracker.step(self.frames[9])["state"], "observing")

    def test_identical_objects_abstain(self):
        tracker = Tracker()
        for frame in self.frames.copy():
            frame[:, 40:] = frame[:, :40]
            result = tracker.step(frame)
        self.assertEqual(result["state"], "abstain")
        self.assertAlmostEqual(result["margin"], 0.)

    def test_motion_is_only_a_prior(self):
        self.assertEqual(infer(self.packets, "motion")["forced_swap"], 1)
        self.assertEqual(infer(self.packets, "position")["forced_swap"], 0)
        self.assertEqual(infer(self.packets, "appearance")["forced_swap"], 1)

    def test_shift_is_not_circular(self):
        a = np.ones((2, 12, 12))
        b = shift(a, np.array([1, -1]), 2)
        self.assertEqual(b.sum(), 240)
        self.assertFalse(b[0, :, -2:].any())
        self.assertFalse(b[1, :, :2].any())

    def test_no_object(self):
        tracker = Tracker()
        self.assertEqual(tracker.step(np.zeros((40, 80), np.uint8))["state"], "missing")
        with self.assertRaises(ValueError):
            tracker.step(self.frames.astype(float))
