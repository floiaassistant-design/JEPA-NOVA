import unittest

import torch

from grounding import (DIRECTIONS, augmented, commands, corpus, infer, labels,
                       translate, trial, world)
from language import TRAIN


class GroundingTests(unittest.TestCase):
    def test_dictionary_order_and_axis(self):
        for axis in (0, 2):
            for flip in (0, 1):
                for sentence, target in zip(commands(axis, "et"), labels(axis, flip)):
                    words = translate(sentence, flip).split()
                    self.assertEqual(words[words.index(TRAIN[0][0])+1], DIRECTIONS[target])
                    self.assertEqual(target.item() // 2, axis // 2)
                    self.assertNotIn(DIRECTIONS[axis ^ 2], words)

    def test_observations_control_choice(self):
        predictions = torch.tensor([[[1.], [2.]], [[4.], [6.]], [[0.], [3.]]])
        for count in (1, 3):
            for flip in (0, 1):
                chosen = infer(predictions, predictions[:, flip], count)
                torch.testing.assert_close(chosen[:, flip], torch.ones(3))
        tied = infer(predictions, predictions.mean(1), 1)
        torch.testing.assert_close(tied, torch.full((3, 2), 0.5))

    def test_no_test_scenes(self):
        for seed in range(180, 185):
            _, train, test, held = world(seed)
            self.assertEqual(len(train[:, 0].unique()), 1504)
            self.assertFalse(held[train[:, [0, 2]]].any())
            self.assertTrue(held[test[:, [0, 2]]].all())

    def test_augmented_pairs(self):
        for g, a in zip(corpus(), augmented()):
            self.assertEqual(len(a), 2 * len(g))
            self.assertEqual(a[:len(g)], g)
            self.assertEqual(sum("<gap>" in s for s in a), 384)
            self.assertFalse(any("maintenant" in s for s in a))

    def test_smoke(self):
        r = trial(180, 2, 2)
        self.assertEqual(r["verbs"]["zero"][0], 0.5)
        self.assertEqual(r["plain_2"]["parameters"], r["augmented_2"]["parameters"])

    def test_factorial_control(self):
        for g, b in zip(augmented(False, False), corpus()):
            self.assertEqual(g, b * 2)
        for hidden, marked in zip(augmented(marker=False), augmented(hide=False)):
            self.assertEqual([len(s.split()) + 2 for s in hidden[-384:]],
                             [len(s.split()) for s in marked[-384:]])
            self.assertTrue(all(s.count("<gap>") == 2 for s in marked[-384:]))
