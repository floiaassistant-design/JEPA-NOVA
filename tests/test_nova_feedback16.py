import unittest

import numpy as np

from nova_feedback16 import forecasts, evaluate, advantage, select


class FeedbackTests(unittest.TestCase):
    def test_select(self):
        a = np.zeros((24, 48))
        b = a+1
        target = a.copy()
        target[:8, 8:16] = 1
        mask = advantage((a, b), target) > 0
        self.assertEqual(mask.sum(), 1)
        np.testing.assert_array_equal(select((a, b), mask), target)

    def test_no_future(self):
        frames = np.random.default_rng(42).integers(256, size=(18, 36, 64), dtype=np.int32)
        for h in (1, 3):
            changed = frames.copy()
            changed[10:] = 0
            before = list(forecasts(frames, h))
            self.assertEqual([x[0] for x in before], list(range(2*h, 18-h)))
            for (t, a, mask, _), (_, b, other, _) in zip(before, forecasts(changed, h)):
                if t <= 9:
                    np.testing.assert_array_equal(mask, other)
                    for key in a:
                        np.testing.assert_array_equal(a[key], b[key])

    def test_static(self):
        row = evaluate(np.zeros((12, 48, 64), dtype=np.int32), 3)
        self.assertEqual(row["count"], 3)
        self.assertEqual(row["active"], 0)
        self.assertIsNone(row["agreement"])

    def test_delayed_motion(self):
        frame = np.random.default_rng(9).integers(256, size=(36, 64), dtype=np.int32)
        frames = [np.roll(frame, i, 1) for i in range(14)]
        for h in (1, 3):
            row = evaluate(frames, h)
            self.assertEqual(row["metrics"]["local"]["mse"], 0)
            self.assertEqual(row["active"], 1)
