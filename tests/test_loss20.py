import unittest

import numpy as np

from nova_loss20 import Monitor, evaluate
from nova_range20 import AbsoluteTrack, forecast
from nova_real18 import LocalTrack


class LossTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((112, 160), np.uint8)
        self.frame[32:80, 24:72] = np.arange(48, dtype=np.uint8)*5
        self.xy = (48,56)

    def test_monitor_does_not_change_track(self):
        monitor = Monitor(self.frame, self.xy)
        original = LocalTrack(self.frame, self.xy, .25)
        anchor = original.model.copy()
        for shift in (8, 24, 64):
            frame = np.roll(self.frame, shift, axis=1)
            np.testing.assert_array_equal(monitor.step(frame)[0], original.step(frame))
            np.testing.assert_array_equal(monitor.anchor, anchor)
            np.testing.assert_array_equal(monitor.tracker.model, original.model)

    def test_confirmation_and_return(self):
        monitor = Monitor(self.frame, self.xy)
        tracker = AbsoluteTrack(self.frame, self.xy, 4)
        blank = np.zeros_like(self.frame)
        for frame, expected in [(blank, False), (blank, True), (self.frame, False)]:
            self.assertEqual(monitor.step(frame)[2]['anchor2'], expected)
            self.assertEqual(tracker.step(frame)[2]['gate'], expected)

    def test_large_motion_and_channels(self):
        rgb = np.stack([self.frame, self.frame//2, 255-self.frame], axis=-1)
        for frame in (self.frame, rgb):
            tracker = AbsoluteTrack(frame, self.xy, 4)
            xy, cost, _ = tracker.step(np.roll(frame, 32, axis=1))
            self.assertEqual(xy, (80,56))
            self.assertEqual(cost, 0)
            self.assertEqual(len(tracker.offsets), 21)

    def test_uniform_edge(self):
        frame = np.zeros_like(self.frame)
        self.assertEqual(AbsoluteTrack(frame, (25,25), 4).step(frame)[0], (25,25))
        with self.assertRaises(ValueError):
            AbsoluteTrack(frame, (20,24), 2)

    def test_transition_ignored(self):
        rows = {t: ((0,0), None, dict(gate=t in (2,4))) for t in range(1,5)}
        result = evaluate(rows, 1, 3, {1:(12,0)}, (0,0))['methods']['gate']
        self.assertEqual((result['false'], result['detected'], result['delay']), (0,1,1))
        self.assertEqual(result['good'], 1)

    def test_prediction_uses_only_past(self):
        rows = {1: ((2,0),), 2: ((999,0),)}
        self.assertEqual(forecast(rows, {1:(2,0), 2:(4,0)}, (0,0)), [2.,1.])
