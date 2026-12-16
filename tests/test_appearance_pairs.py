import unittest

from appearance_pairs import decide, matrices, observations
from partial_pairs import partial
from reliable_pairs import adaptive, sudden, variance


class CueTests(unittest.TestCase):
    def test_motion_and_order(self):
        for (h, o, y), past, opts, swap in observations(64, 15, missing=0):
            for build in (matrices, adaptive):
                direct = build(h, o, past, opts, swap)
                reverse = build(h, o[::-1], past, opts[::-1], swap)
                for k, m in direct.items():
                    self.assertEqual(reverse[k], [row[::-1] for row in m])
                ids = decide(direct['motion'], 4)
                self.assertEqual(partial((h, o, y), 4),
                                 (ids.count(y)/len(ids), ids.count(None)/len(ids)))

    def test_no_cue(self):
        for (h, o, _), past, opts, swap in observations(32, 99, 'target', missing=1):
            values = adaptive(h, o, past, opts, swap)
            self.assertEqual(values['adaptive'], values['motion'])
            self.assertEqual(values['fusion'], values['motion'])

    def test_sudden_and_clone(self):
        low = observations(32, 19, missing=0)
        clone = observations(32, 19, 'target', clone=True, missing=0)
        for a, b in zip(low, clone, strict=True):
            self.assertEqual(a[1:], b[1:])
            self.assertIsNone(b[0][2])
        for a, b in zip(observations(32, 19), sudden(32, 19, 'clean'), strict=True):
            self.assertEqual(a[:2], b[:2])
            if a[2]:
                self.assertNotEqual(a[2], b[2])

    def test_variance(self):
        self.assertEqual(variance([[(0,)*3]*3]*2), .01)
        self.assertEqual(variance([[(-1,)*3, (0,)*3, (1,)*3]]*2), 1)
