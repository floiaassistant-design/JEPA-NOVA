import unittest

import torch

from context import DIRECTIONS, Reader, cases, events, training, trial, world


class ContextTests(unittest.TestCase):
    def test_splits(self):
        trained = set(sum(training(), []))
        for label, groups in cases().items():
            self.assertFalse(trained.intersection(sum(groups, [])), label)
        for seed in (*range(70, 75), *range(80, 85)):
            _, train, test, held = world(seed)
            self.assertFalse(held[train[:, [0, 2]]].any())
            self.assertTrue(held[test[:, [0, 2]]].all())

    def test_balanced_distractors(self):
        for label in ("before", "after", "new_before", "new_after"):
            for target, group in zip(DIRECTIONS, cases()[label]):
                self.assertEqual(len(set(group)), 24)
                for s in group:
                    words = s.split()
                    self.assertTrue(all(words.count(d) == 1 for d in DIRECTIONS))
                    verb = next(w for w in words if w in ("prends", "choisis"))
                    offset = 8 if label.endswith("before") else 1
                    self.assertEqual(words[words.index(verb) + offset], target)

    def test_clause_reset(self):
        self.assertEqual(list(events("choisis et droite")), [])
        seq = list(events("choisis malgré le panneau haut droite puis évite bas", span=True))
        self.assertEqual([cue for _, cue in seq],
                         [("choisis", "malgré", "le", "panneau"), ("haut",), ("évite",)])
        self.assertEqual(len(list(events("choisis haut droite et évite bas", last=True))), 2)

    def test_unseen_and_empty(self):
        for mode in ("gated", "span"):
            reader = Reader(mode)
            self.assertNotIn("signal", reader.cues)
            with torch.no_grad():
                reader.weights.normal_()
            for label in ("absent", "unknown"):
                self.assertEqual(reader(reader.encode(cases()[label])).abs().sum().item(), 0)

    def test_smoke(self):
        result = trial(80, world_steps=2, text_steps=3, extension=True)
        for mode in ("gated", "span"):
            self.assertEqual(result[mode]["absent"][0], 0.25)
            self.assertNotEqual(result[mode]["cue_weights"]["panneau"], 0.5)
