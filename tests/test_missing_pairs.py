import math
import random
import unittest

from missing_pairs import choices, costs, outcome, replace, sample
from partial_pairs import partial, VELOCITY
from adaptive_pairs import scores


class MissingPairsTests(unittest.TestCase):
    def test_inversion_and_baseline(self):
        rng = random.Random(12)
        for scene in sample(128, 45):
            ref = scores(scene, dict(velocity=VELOCITY, near=VELOCITY, far=VELOCITY), True)
            self.assertEqual(outcome(scene, VELOCITY, math.inf, math.inf)[1], ref['velocity'])
            for target in (False, True):
                h, o, y = replace(scene, rng, target, True)
                self.assertEqual(y is None, target)
                self.assertNotEqual(o[0], o[1])
                self.assertEqual(o[1-scene[2] if target else scene[2]],
                                 scene[1][1-scene[2] if target else scene[2]])
                rev = h, o[::-1], None if target else 1-y
                self.assertEqual(partial((h, o, y), 4), partial(rev, 4))
                self.assertEqual(outcome((h, o, y), VELOCITY, 4, 3),
                                 outcome(rev, VELOCITY, 4, 3))

    def test_rejection_and_ties(self):
        h = [[(0, 0)]*3, [(3, 0)]*3]
        self.assertEqual(partial((h, [(7, 0), (3, 0)], None), 1), (0, 1))
        self.assertEqual(partial((h, [(1, 0), (8, 0)], 0), 1), (.5, .5))
        self.assertEqual(choices([[1, 1], [1, 1]], 1), (0, 1))
        with self.assertRaises(ValueError):
            costs(h, [(0, 0), (1, 1)], [0, 1, 2])
