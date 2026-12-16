import unittest

from adaptive_pairs import branch, scores, shifts, train
from joint_pairs import compare
from pair_rank import scenes


class AssociationTests(unittest.TestCase):
    def test_past_and_candidates(self):
        models, counts = train(19)
        self.assertGreater(min(counts.values()), 0)
        batch = list(scenes(128, 42, shifts=shifts(42, (0, 1, 3))))
        for h, o, y in filter(None, batch):
            self.assertEqual(branch(h), branch(h[::-1]))
            for joint in (False, True):
                self.assertEqual(scores((h, o, y), models, joint),
                                 scores((h, o[::-1], 1-y), models, joint))
            self.assertEqual(scores((h, o, y), models, True),
                             scores((h[::-1], o, 1-y), models, True))
        self.assertEqual(compare([None, None], models)['joint']['rank'], 0)

    def test_zero_radius(self):
        self.assertEqual(list(scenes(64, 2)), list(scenes(64, 2, shifts=shifts(2, (0,)))))
