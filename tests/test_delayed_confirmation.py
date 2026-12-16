import unittest

from delayed_confirmation import confirmed_events


class DelayedConfirmationTests(unittest.TestCase):
    def test_simultaneous(self):
        self.assertEqual(confirmed_events([.3, .3], [.1, .3], [0., .04], .2, 0.),
                         [(.04, .04)])

    def test_confirmation_after_onset(self):
        self.assertEqual(confirmed_events([.3, .1], [.1, .3], [0., .04], .2, .05),
                         [(0., .04)])

    def test_no_backdating_or_late_confirmation(self):
        self.assertEqual(confirmed_events([.3, 0.], [0., .4], [0., .11], .2, .10), [])

    def test_exact_deadline(self):
        self.assertEqual(confirmed_events([.3, 0.], [0., .3], [1., 1.1], .2, .10),
                         [(1., 1.1)])

    def test_confirmation_before_candidate_does_not_count(self):
        self.assertEqual(confirmed_events([0., .3], [.4, .1], [0., .04], .2, .10), [])

    def test_refractory_starts_at_emission(self):
        self.assertEqual(confirmed_events([.3, 0., .3, .3], [0., .4, .4, .4],
                                          [0., .05, .23, .26], .2, .10),
                         [(0., .05), (.26, .26)])

    def test_expired_candidate_can_be_replaced(self):
        self.assertEqual(confirmed_events([.3, .3], [0., .4], [0., .11], .2, .10),
                         [(.11, .11)])

    def test_prefix_invariance(self):
        x, y, t = [.3, 0., .4, .4], [0., .4, .1, .4], [0., .05, .3, .35]
        full = confirmed_events(x, y, t, .2, .10)
        for i in range(1, len(t) + 1):
            self.assertEqual(confirmed_events(x[:i], y[:i], t[:i], .2, .10),
                             [event for event in full if event[1] <= t[i - 1]])

    def test_invalid_inputs(self):
        for scores, evidence, times, wait in [
            ([1], [], [0], .1), ([1, 1], [1, 1], [0, 0], .1),
            ([1], [1], [0], -.1), ([1], [1], [float("nan")], .1)
        ]:
            with self.assertRaises(ValueError):
                confirmed_events(scores, evidence, times, .2, wait)


if __name__ == "__main__":
    unittest.main()
