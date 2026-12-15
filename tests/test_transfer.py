import unittest

import torch

from language import TEST
from transfer import LocalReader, conditions, corpus, incise, trial, world


class TransferTests(unittest.TestCase):
    def test_reserved_words_and_scenes(self):
        reader = LocalReader(corpus())
        self.assertTrue(set("nonobstant ce nouveau signal".split()).isdisjoint(reader.index))
        for seed in range(90, 95):
            _, train, test, held = world(seed)
            self.assertFalse(held[train[:, [0, 2]]].any())
            self.assertTrue(held[test[:, [0, 2]]].all())

    def test_factorial(self):
        texts = set(sum(corpus(), []))
        self.assertEqual(len(dict(conditions())), 9)
        for _, cue in conditions():
            for before in (True, False):
                cases = set(sum(incise(TEST, cue, before), []))
                self.assertEqual(len(cases), 96)
                self.assertTrue(texts.isdisjoint(cases))

    def test_unknown_slots_and_padding(self):
        reader = LocalReader(corpus())
        x = reader.encode([["choisis droite", "choisis ce signal droite"]])
        self.assertEqual(x[0, 1, 1:3].tolist(), [0, 0])
        torch.testing.assert_close(reader(x)[0, 0], reader(x[:, :1, :2])[0, 0])

    def test_smoke(self):
        result = trial(90, 2, 2)
        for name in ("local", "filtered", "span"):
            for key, _ in conditions():
                for direction, state in result[name][key]:
                    self.assertTrue(0 <= direction <= 1 and 0 <= state <= 1)

    def test_mask_is_training_only(self):
        reader = LocalReader(corpus(), 1234)
        x = reader.encode(corpus())
        reader.eval()
        expected = reader(x)
        reader.train()
        self.assertFalse(torch.equal(reader(x), expected))
        reader.eval()
        torch.testing.assert_close(reader(x), expected)

    def test_length_controls(self):
        from transfer import mask_conditions
        index = LocalReader(corpus()).index
        for key, cue in mask_conditions():
            if key != "000":
                self.assertTrue(set(cue.split()).isdisjoint(index))
