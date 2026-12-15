from collections import Counter
import unittest
from unittest.mock import patch

import torch

from stability import FIXED, VARIED, UNSEEN, Gradual, examples, language, dynamics


class StabilityTests(unittest.TestCase):
    def test_matched_corpora(self):
        def counts(cues):
            return [Counter(" ".join(group).split()) for group in examples(cues)]
        fixed = counts(FIXED)
        self.assertEqual(fixed, counts(VARIED))
        self.assertTrue(set(" ".join(UNSEEN).split()).isdisjoint(fixed[0]))
        self.assertEqual([len(s.split()) for s in UNSEEN], [1, 3, 5, 7])
        for group in examples(VARIED):
            self.assertEqual(Counter(len(s.split()) for s in group), {5: 96, 11: 96, 15: 96})

    def test_schedule(self):
        obj = Gradual(True, 1)
        obj.step = 0
        with patch.object(Gradual, "__call__", return_value=torch.tensor(2.)) as future:
            values = [obj.combine(0., None, None, None, None, None).item() for _ in range(151)]
            self.assertEqual(future.call_count, 151)
            self.assertEqual(values[0], 0.)
            self.assertAlmostEqual(values[74], 74/149)
            self.assertEqual(values[149:], [1., 1.])

    def test_same_reference(self):
        text = language(110, 2, 2)
        runs = dynamics(110, 2)
        self.assertAlmostEqual(text["categorical"], runs["standard"]["accuracy"])
        self.assertEqual(text["fixed"]["parameters"], text["varied"]["parameters"])
        self.assertEqual(runs["standard"]["parameters"], runs["gradual"]["parameters"])

    def test_refocus(self):
        from stability import Refocus
        obj = Refocus(True, 1)
        for step, expected in ((0, 0), (149, 0.5), (400, 0.5), (499, 0.1)):
            obj.step = step
            self.assertAlmostEqual(obj.weight(), expected)
