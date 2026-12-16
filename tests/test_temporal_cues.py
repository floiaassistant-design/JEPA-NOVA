import unittest

from temporal_cues import align, alternatives, batches
from wait_policy import bucket, fit


class TemporalTests(unittest.TestCase):
    def test_alignment_and_ties(self):
        a, b, mid = [[(x,)*3]*2 for x in (0, 2, 1)]
        self.assertEqual(align((a, b), (b, a)), (a, b))
        self.assertEqual(align((mid, mid), (a, b)), (mid, mid))

    def test_future_order_and_causality(self):
        fresh = batches(64, 18, 'target', .3, 0)
        shared = batches(64, 18, 'target', .3, 1)
        for (scene, past, views, _), (_, _, persistent, _) in zip(fresh, shared, strict=True):
            h, o, _ = scene
            a = alternatives(h, o, past, views, None)
            b = alternatives(h, o, past, persistent, None)
            self.assertEqual(a['now'], b['now'])
            if views:
                first, extra, future = views
                self.assertEqual(first, persistent[0])
                self.assertEqual(bucket(h, o, past, first), bucket(h, o, past, first[::-1]))
                rev = alternatives(h, o, past, (first, extra, future[::-1]), None)
                self.assertEqual(a, rev)
            else:
                self.assertEqual(a['now'], a['later'])

    def test_learning(self):
        def row(key):
            return ('jump', 'clean', key, (0, 1), (1, 0))
        policy = fit([row(-1)]*40+[row(1)]*31+[row(2)]*32)
        self.assertFalse(policy[-1]['wait'])
        self.assertFalse(policy[1]['wait'])
        self.assertTrue(policy[2]['wait'])
